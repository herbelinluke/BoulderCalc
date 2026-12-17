# matcher.py

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point

from .attributes import compute_basic_attributes, safe_log_ratio
from .shape import attach_shape_signatures, shape_similarity
from .surface3d import (
    descriptor_similarity,
    register_surfaces,
    surface_score,
)


class BoulderMatcher:
    def __init__(
        self,
        before,
        after,
        search_radius: float = 200.0,
        min_score: float = 0.55,
        n_contour_points: int = 64,
        use_surface3d: bool = False,
        shortlist_k: int = 5,
        stationary_radius: float = 0.75,
        stationary_min_footprint: float = 0.55,
        stationary_min_iou: float = 0.15,
    ):
        self.before = before
        self.after = after
        self.search_radius = search_radius
        self.min_score = min_score
        self.n_contour_points = n_contour_points
        self.use_surface3d = use_surface3d
        self.shortlist_k = shortlist_k
        # Lock near-stationary pairs before long-range Hungarian so far
        # impostors cannot steal local twins (assignment order bug).
        self.stationary_radius = stationary_radius
        self.stationary_min_footprint = stationary_min_footprint
        self.stationary_min_iou = stationary_min_iou

        # Surfaces keyed by source_fid (int), optional
        self.before_surfaces = getattr(before, "surfaces", None) or {}
        self.after_surfaces = getattr(after, "surfaces", None) or {}
        if use_surface3d and (not self.before_surfaces or not self.after_surfaces):
            # Fall back silently to 2D if surfaces were not computed
            self.use_surface3d = False

        if self.use_surface3d:
            self.weights = {
                "surface": 0.55,
                "footprint": 0.30,
                "distance": 0.15,
            }
        else:
            # Legacy shape-first weights
            self.weights = {
                "shape": 0.70,
                "volume": 0.20,
                "distance": 0.10,
            }

    def _footprint_score(self, before_row, after_row) -> float:
        sig_a = (before_row["shape_sig"], before_row.get("orientation", float("nan")))
        sig_b = (after_row["shape_sig"], after_row.get("orientation", float("nan")))
        contour_score = shape_similarity(
            before_row.geometry,
            after_row.geometry,
            n=self.n_contour_points,
            sig_a=sig_a,
            sig_b=sig_b,
        )
        area_score = math.exp(-safe_log_ratio(before_row["area"], after_row["area"]))
        return 0.70 * contour_score + 0.30 * area_score

    def score_pair(self, before_row, after_row) -> float:
        """Legacy 2D-only score (used when use_surface3d is False)."""
        distance = before_row.geometry.centroid.distance(after_row.geometry.centroid)
        distance_score = max(0.0, 1.0 - distance / self.search_radius)
        shape_score = self._footprint_score(before_row, after_row)

        if not np.isnan(before_row["volume"]) and not np.isnan(after_row["volume"]):
            volume_score = math.exp(
                -safe_log_ratio(before_row["volume"], after_row["volume"])
            )
        else:
            volume_score = 0.5

        return (
            self.weights.get("shape", 0.70) * shape_score
            + self.weights.get("volume", 0.20) * volume_score
            + self.weights.get("distance", 0.10) * distance_score
        )

    def _fid(self, row) -> int | None:
        if "source_fid" in row.index and pd.notna(row["source_fid"]):
            return int(row["source_fid"])
        return None

    def _stage1_score(self, before_row, after_row) -> tuple[float, float, float]:
        """Cheap score for shortlisting: footprint + descriptor (+ distance)."""
        distance = before_row.geometry.centroid.distance(after_row.geometry.centroid)
        distance_score = max(0.0, 1.0 - distance / self.search_radius)
        footprint = self._footprint_score(before_row, after_row)

        bf = self._fid(before_row)
        af = self._fid(after_row)
        desc_sim = 0.5
        if (
            bf is not None
            and af is not None
            and bf in self.before_surfaces
            and af in self.after_surfaces
        ):
            sb = self.before_surfaces[bf]
            sa = self.after_surfaces[af]
            if sb.has_surface and sa.has_surface:
                desc_sim = descriptor_similarity(sb.descriptors, sa.descriptors)

        # Shortlist ranking: blend footprint and descriptor
        stage1 = 0.55 * footprint + 0.30 * desc_sim + 0.15 * distance_score
        return stage1, footprint, desc_sim

    def _stage2_score(
        self, before_row, after_row, footprint: float, desc_sim: float
    ) -> dict:
        """ICP surface score + final blended score."""
        distance = before_row.geometry.centroid.distance(after_row.geometry.centroid)
        distance_score = max(0.0, 1.0 - distance / self.search_radius)

        bf = self._fid(before_row)
        af = self._fid(after_row)
        used_3d = False
        icp = {
            "icp_rmse_m": float("nan"),
            "inlier_frac": float("nan"),
            "yaw_deg": float("nan"),
            "tilt_deg": float("nan"),
            "icp_score": 0.0,
            "high_tilt": False,
        }
        surf = float("nan")

        if (
            bf is not None
            and af is not None
            and bf in self.before_surfaces
            and af in self.after_surfaces
        ):
            sb = self.before_surfaces[bf]
            sa = self.after_surfaces[af]
            if sb.has_surface and sa.has_surface and len(sb.points) and len(sa.points):
                icp = register_surfaces(sb.points, sa.points)
                surf = surface_score(icp, desc_sim)
                used_3d = True

        if used_3d and math.isfinite(surf):
            final = (
                self.weights["surface"] * surf
                + self.weights["footprint"] * footprint
                + self.weights["distance"] * distance_score
            )
        else:
            # 2D fallback
            final = 0.85 * footprint + 0.15 * distance_score
            used_3d = False

        return {
            "score": final,
            "footprint_score": footprint,
            "descriptor_sim": desc_sim,
            "surface_score": surf if used_3d else float("nan"),
            "used_3d": used_3d,
            "high_tilt": bool(icp.get("high_tilt", False)),
            **{k: v for k, v in icp.items() if k != "high_tilt"},
        }

    @staticmethod
    def _pair_iou(geom_a, geom_b) -> float:
        try:
            inter = geom_a.intersection(geom_b).area
            union = geom_a.union(geom_b).area
            return float(inter / union) if union > 0 else 0.0
        except Exception:
            return 0.0

    def _score_stationary_candidate(self, before_row, after_row) -> dict | None:
        """Score a near-site pair for the stationary lock pass."""
        d = before_row.geometry.centroid.distance(after_row.geometry.centroid)
        if d > self.stationary_radius:
            return None
        iou = self._pair_iou(before_row.geometry, after_row.geometry)
        if self.use_surface3d:
            stage1, footprint, desc_sim = self._stage1_score(before_row, after_row)
            if footprint < self.stationary_min_footprint and iou < self.stationary_min_iou:
                return None
            detail = self._stage2_score(
                before_row, after_row, footprint=footprint, desc_sim=desc_sim
            )
            # Accept strong local footprint even if blended score is shy of min_score
            if detail["score"] < self.min_score and footprint < max(
                self.stationary_min_footprint, 0.70
            ):
                if iou < max(self.stationary_min_iou, 0.30):
                    return None
            detail = dict(detail)
            detail["iou"] = iou
            detail["stage1"] = stage1
            return detail
        score = self.score_pair(before_row, after_row)
        footprint = self._footprint_score(before_row, after_row)
        if footprint < self.stationary_min_footprint and iou < self.stationary_min_iou:
            return None
        if score < self.min_score and footprint < max(self.stationary_min_footprint, 0.70):
            if iou < max(self.stationary_min_iou, 0.30):
                return None
        return {"score": score, "footprint_score": footprint, "iou": iou}

    def _stationary_prepass(
        self,
        before_gdf: gpd.GeoDataFrame,
        after_gdf: gpd.GeoDataFrame,
        before_by_id,
        after_by_id,
    ) -> list[dict]:
        """
        Lock high-confidence near-stationary pairs before long-range search.

        Returns candidate detail dicts (before_id, after_id, score, …) already
        1–1 assigned via Hungarian on the stationary subgraph only.
        """
        if self.stationary_radius is None or self.stationary_radius <= 0:
            return []
        if before_gdf.empty or after_gdf.empty:
            return []

        before_pts = before_gdf.copy()
        before_pts["geometry"] = before_pts.geometry.centroid
        after_pts = after_gdf.copy()
        after_pts["geometry"] = after_pts.geometry.centroid
        before_buf = before_pts.copy()
        before_buf["geometry"] = before_buf.geometry.buffer(self.stationary_radius)

        joined = gpd.sjoin(
            before_buf[["before_id", "geometry"]],
            after_pts[["after_id", "geometry"]],
            how="inner",
            predicate="intersects",
        )
        if joined.empty:
            return []

        cand: list[dict] = []
        for before_id, after_id in zip(
            joined["before_id"].to_numpy(), joined["after_id"].to_numpy()
        ):
            before_row = before_by_id.loc[int(before_id)]
            after_row = after_by_id.loc[int(after_id)]
            detail = self._score_stationary_candidate(before_row, after_row)
            if detail is None:
                continue
            cand.append(
                {
                    "before_id": int(before_id),
                    "after_id": int(after_id),
                    **detail,
                }
            )

        if not cand:
            return []

        cdf = pd.DataFrame(cand)
        before_ids = sorted(cdf["before_id"].unique())
        after_ids = sorted(cdf["after_id"].unique())
        bi = {v: i for i, v in enumerate(before_ids)}
        aj = {v: i for i, v in enumerate(after_ids)}
        cost = np.ones((len(before_ids), len(after_ids))) * 9999.0
        lookup: dict[tuple[int, int], dict] = {}
        for _, row in cdf.iterrows():
            i, j = bi[row["before_id"]], aj[row["after_id"]]
            cost[i, j] = 1.0 - float(row["score"])
            lookup[(int(row["before_id"]), int(row["after_id"]))] = row.to_dict()

        locked: list[dict] = []
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] >= 9999:
                continue
            score = 1.0 - cost[i, j]
            # Stationary: allow slightly below global min_score when IoU/footprint strong
            b_id, a_id = before_ids[i], after_ids[j]
            detail = lookup[(b_id, a_id)]
            fp = float(detail.get("footprint_score", 0.0) or 0.0)
            iou = float(detail.get("iou", 0.0) or 0.0)
            if score < self.min_score and fp < 0.70 and iou < 0.30:
                continue
            detail = dict(detail)
            detail["score"] = score
            detail["match_stage"] = "stationary"
            locked.append(detail)

        print(
            f"Stationary pre-pass (≤{self.stationary_radius} m): "
            f"{len(cdf)} candidates → {len(locked)} locked",
            flush=True,
        )
        return locked

    def _build_match_record(
        self,
        before_row,
        after_row,
        detail: dict,
        match_stage: str,
    ) -> tuple[dict, dict]:
        """Build match + vector records from a scored pair detail dict."""
        score = float(detail.get("score", detail.get("match_score", 0.0)))
        dx = after_row["centroid_x"] - before_row["centroid_x"]
        dy = after_row["centroid_y"] - before_row["centroid_y"]
        distance = math.sqrt(dx**2 + dy**2)

        rotation = detail.get("yaw_deg", np.nan)
        if rotation is None or (isinstance(rotation, float) and np.isnan(rotation)):
            rotation = np.nan
            if not np.isnan(before_row["orientation"]) and not np.isnan(
                after_row["orientation"]
            ):
                diff = abs(before_row["orientation"] - after_row["orientation"]) % 180
                rotation = min(diff, 180 - diff)

        record = {
            "before_id": int(before_row["before_id"]),
            "after_id": int(after_row["after_id"]),
            "match_score": score,
            "dx": dx,
            "dy": dy,
            "distance_m": distance,
            "rotation_deg": rotation,
            "before_area": before_row["area"],
            "after_area": after_row["area"],
            "before_volume": before_row["volume"],
            "after_volume": after_row["volume"],
            "match_stage": match_stage,
            "geometry": after_row.geometry,
        }
        if self.use_surface3d:
            record.update(
                {
                    "surface_score": detail.get("surface_score", np.nan),
                    "icp_rmse_m": detail.get("icp_rmse_m", np.nan),
                    "inlier_frac": detail.get("inlier_frac", np.nan),
                    "yaw_deg": detail.get("yaw_deg", np.nan),
                    "tilt_deg": detail.get("tilt_deg", np.nan),
                    "high_tilt": bool(detail.get("high_tilt", False)),
                    "descriptor_sim": detail.get("descriptor_sim", np.nan),
                    "footprint_score": detail.get("footprint_score", np.nan),
                    "used_3d": bool(detail.get("used_3d", False)),
                }
            )
            for side, row in (("before", before_row), ("after", after_row)):
                for col in ("max_height", "rugosity"):
                    if col in row.index:
                        record[f"{side}_{col}"] = row[col]
        elif "footprint_score" in detail:
            record["footprint_score"] = detail.get("footprint_score", np.nan)

        if "source_fid" in before_row.index and pd.notna(before_row["source_fid"]):
            record["before_fid"] = int(before_row["source_fid"])
        if "source_fid" in after_row.index and pd.notna(after_row["source_fid"]):
            record["after_fid"] = int(after_row["source_fid"])

        vector = {
            "before_id": record["before_id"],
            "after_id": record["after_id"],
            "match_score": score,
            "distance_m": distance,
            "rotation_deg": rotation,
            "match_stage": match_stage,
            "geometry": LineString(
                [before_row.geometry.centroid, after_row.geometry.centroid]
            ),
        }
        return record, vector

    def match(self):
        before_gdf = self.before.polygons.copy()
        after_gdf = self.after.polygons.copy()

        if before_gdf.crs != after_gdf.crs:
            after_gdf = after_gdf.to_crs(before_gdf.crs)

        before_gdf = compute_basic_attributes(before_gdf).reset_index(drop=True)
        after_gdf = compute_basic_attributes(after_gdf).reset_index(drop=True)

        before_gdf = attach_shape_signatures(before_gdf, n=self.n_contour_points)
        after_gdf = attach_shape_signatures(after_gdf, n=self.n_contour_points)

        before_gdf["before_id"] = before_gdf.index
        after_gdf["after_id"] = after_gdf.index

        before_by_id = before_gdf.set_index("before_id", drop=False)
        after_by_id = after_gdf.set_index("after_id", drop=False)

        match_records: list[dict] = []
        vector_records: list[dict] = []
        matched_before: set[int] = set()
        matched_after: set[int] = set()

        # --- Pass 1: lock near-stationary twins ---
        stationary = self._stationary_prepass(
            before_gdf, after_gdf, before_by_id, after_by_id
        )
        for detail in stationary:
            b_id, a_id = int(detail["before_id"]), int(detail["after_id"])
            before_row = before_by_id.loc[b_id]
            after_row = after_by_id.loc[a_id]
            rec, vec = self._build_match_record(
                before_row, after_row, detail, match_stage="stationary"
            )
            match_records.append(rec)
            vector_records.append(vec)
            matched_before.add(b_id)
            matched_after.add(a_id)

        # --- Pass 2: long-range search on leftovers ---
        candidate_rows: list[dict] = []
        remain_before = before_gdf[~before_gdf["before_id"].isin(matched_before)]
        remain_after = after_gdf[~after_gdf["after_id"].isin(matched_after)]

        if len(remain_before) and len(remain_after):
            before_pts = remain_before.copy()
            before_pts["geometry"] = before_pts.geometry.centroid
            after_pts = remain_after.copy()
            after_pts["geometry"] = after_pts.geometry.centroid

            before_buf = before_pts.copy()
            before_buf["geometry"] = before_buf.geometry.buffer(self.search_radius)

            joined = gpd.sjoin(
                before_buf[["before_id", "geometry"]],
                after_pts[["after_id", "geometry"]],
                how="inner",
                predicate="intersects",
            )

            raw: list[dict] = []
            for before_id, after_id in zip(
                joined["before_id"].to_numpy(),
                joined["after_id"].to_numpy(),
            ):
                before_id, after_id = int(before_id), int(after_id)
                if before_id in matched_before or after_id in matched_after:
                    continue
                before_row = before_by_id.loc[before_id]
                after_row = after_by_id.loc[after_id]
                d = Point(before_row["centroid_x"], before_row["centroid_y"]).distance(
                    Point(after_row["centroid_x"], after_row["centroid_y"])
                )
                if d > self.search_radius:
                    continue

                if self.use_surface3d:
                    stage1, footprint, desc_sim = self._stage1_score(before_row, after_row)
                    raw.append(
                        {
                            "before_id": before_id,
                            "after_id": after_id,
                            "stage1": stage1,
                            "footprint": footprint,
                            "desc_sim": desc_sim,
                        }
                    )
                else:
                    score = self.score_pair(before_row, after_row)
                    if score >= self.min_score:
                        candidate_rows.append(
                            {
                                "before_id": before_id,
                                "after_id": after_id,
                                "score": score,
                                "match_stage": "search",
                            }
                        )

            if self.use_surface3d and raw:
                raw_df = pd.DataFrame(raw)
                shortlisted = (
                    raw_df.sort_values(["before_id", "stage1"], ascending=[True, False])
                    .groupby("before_id", sort=False)
                    .head(self.shortlist_k)
                )
                n_icp = len(shortlisted)
                print(
                    f"3D search stage-1: {len(raw_df)} candidates → "
                    f"{n_icp} shortlisted for ICP (k={self.shortlist_k})",
                    flush=True,
                )
                for i, (_, row) in enumerate(shortlisted.iterrows()):
                    if i > 0 and i % max(1, n_icp // 10) == 0:
                        print(f"  ICP {i}/{n_icp} …", flush=True)
                    before_row = before_by_id.loc[int(row["before_id"])]
                    after_row = after_by_id.loc[int(row["after_id"])]
                    detail = self._stage2_score(
                        before_row,
                        after_row,
                        footprint=float(row["footprint"]),
                        desc_sim=float(row["desc_sim"]),
                    )
                    if detail["score"] >= self.min_score:
                        candidate_rows.append(
                            {
                                "before_id": int(row["before_id"]),
                                "after_id": int(row["after_id"]),
                                "match_stage": "search",
                                **detail,
                            }
                        )

        candidates = pd.DataFrame(candidate_rows)

        if not candidates.empty:
            before_ids = sorted(candidates["before_id"].unique())
            after_ids = sorted(candidates["after_id"].unique())
            before_id_to_row = {v: i for i, v in enumerate(before_ids)}
            after_id_to_col = {v: i for i, v in enumerate(after_ids)}

            cost_matrix = np.ones((len(before_ids), len(after_ids))) * 9999
            detail_lookup: dict[tuple[int, int], dict] = {}

            for _, row in candidates.iterrows():
                i = before_id_to_row[row["before_id"]]
                j = after_id_to_col[row["after_id"]]
                cost_matrix[i, j] = 1.0 - row["score"]
                detail_lookup[(int(row["before_id"]), int(row["after_id"]))] = row.to_dict()

            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for i, j in zip(row_ind, col_ind):
                cost = cost_matrix[i, j]
                if cost >= 9999:
                    continue
                score = 1.0 - cost
                if score < self.min_score:
                    continue

                before_id = before_ids[i]
                after_id = after_ids[j]
                if before_id in matched_before or after_id in matched_after:
                    continue
                before_row = before_by_id.loc[before_id]
                after_row = after_by_id.loc[after_id]
                detail = detail_lookup.get((before_id, after_id), {})
                detail = dict(detail)
                detail["score"] = score
                rec, vec = self._build_match_record(
                    before_row, after_row, detail, match_stage="search"
                )
                match_records.append(rec)
                vector_records.append(vec)
                matched_before.add(before_id)
                matched_after.add(after_id)

        if not match_records:
            empty_matches = gpd.GeoDataFrame({"geometry": []}, crs=before_gdf.crs)
            empty_vectors = gpd.GeoDataFrame({"geometry": []}, crs=before_gdf.crs)
            return {
                "matches": empty_matches,
                "appeared": after_gdf,
                "disappeared": before_gdf,
                "vectors": empty_vectors,
            }

        matches = gpd.GeoDataFrame(match_records, crs=before_gdf.crs)
        vectors = gpd.GeoDataFrame(vector_records, crs=before_gdf.crs)

        disappeared = before_gdf[~before_gdf["before_id"].isin(matched_before)].copy()
        appeared = after_gdf[~after_gdf["after_id"].isin(matched_after)].copy()

        for gdf in (appeared, disappeared):
            if "shape_sig" in gdf.columns:
                gdf.drop(columns=["shape_sig"], inplace=True)

        n_stat = int((matches["match_stage"] == "stationary").sum()) if len(matches) else 0
        n_search = int((matches["match_stage"] == "search").sum()) if len(matches) else 0
        print(f"Matches: {len(matches)} (stationary={n_stat}, search={n_search})", flush=True)

        return {
            "matches": matches,
            "appeared": appeared,
            "disappeared": disappeared,
            "vectors": vectors,
        }
