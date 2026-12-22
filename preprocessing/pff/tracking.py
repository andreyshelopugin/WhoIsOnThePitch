import bz2
import warnings
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
from tqdm import tqdm

from config import config
from utils.functions import save_feather

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)


class CoordinatesPreprocessing(object):
    """Parse PFF FC broadcast tracking archives into per-game Feather tables, attach
    causal player velocities, and derive which end each team defended.

    Four properties of this feed drive the design; all are measured, not assumed:

    1. Positions carry 3 decimals (millimetres) and are already filtered upstream. `x` is
       PFF's UNSMOOTHED coordinate, not a raw detection; `x_smoothed` is a second,
       heavier, bidirectional pass and is unusable as a feature because it sees the
       future.

    2. Roughly half of all frames repeat the previous position exactly. Duplication is
       synchronous across the squad and carries no new observation, so those frames are
       excluded from velocity estimation.

    3. frame_id runs contiguously across period boundaries while the video clock does
       not — dropouts of up to ~139s occur without advancing the frame counter. Time
       gaps are therefore checked on the clock, not on frame counts.

    4. Which end a team defends is measured from the goalkeepers. In the extra time of two
       of the three games that have it the keepers and the meta flag disagree, and there the
       shots show the meta is right: EventsPreprocessing.mirrored_attack_sides flips them.
    """

    def __init__(self, is_overwrite=True):
        self.is_overwrite = is_overwrite

        self.confidence_map = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}

        # PFF delivers exactly 3 decimals: 13.93% of raw x values are exact at 2 places,
        # 100.00% at 3. Rounding further is pure loss — float32
        # costs 4 bytes at any precision, and velocity is built from differences, where a
        # discarded digit shows up directly as noise.
        self.coords_decimals = 3

        # ---- velocity estimation ----
        # Window of 15 raw frames: ~0.50s, holding ~8 non-duplicated points. Chosen on
        # physiological grounds — the time a player takes to develop a run — and NOT
        # tuned on this data. Tuning is not possible
        # here: the noise estimate needed for an RMSE-optimal length cannot be recovered
        # from an already-filtered signal.
        #
        # Because the estimator fits a line, the result describes the window's WEIGHTED
        # centroid, before the frame it is filed under: ~0.25s with uniform weights, ~0.03s
        # with the decay below. That offset is reported per row in v_lag_s rather than left
        # implicit.
        self.velocity_window = 15
        self.target_real_points = 8

        # Exponential forgetting inside the window: a point this many seconds old weighs 1/e.
        # None = uniform weights.
        # This one IS tuned, against a centred +-7 frame fit (sees the future, so a reference
        # only): the RMSE over 18 team-periods of 18 games (5.5M points) is 0.67 m/s uniform,
        # 0.50 at 0.10, 0.44 at 0.06 and 0.05, 0.45 at 0.04, 0.49 at 0.03; the decay beats
        # uniform in 18 of 18. The same order holds against a forward-only fit that shares no point
        # with the window (MAE 0.77 uniform, 0.65 at 0.06). The signal is already filtered
        # upstream, so averaging longer buys little noise and costs lag.
        # On the 54 consistent games only (visible real points): mean RMSE
        # 0.670 uniform, 0.454 at 0.10, 0.378 at 0.06, 0.371 at 0.05, 0.379 at 0.04, 0.406 at 0.03; 0.05 is the best
        # in 54 of 54, 0.06 worse by 1.9%.
        self.velocity_decay_s = 0.05

        # ---- acceleration ----
        # A quadratic through the real points of the last accel_window frames (~1.0 s), uniform weights: ax, ay =
        # its second derivative. Causal, and noisy: on two clean games the causal estimate correlates only
        # 0.3-0.4 with a centred one, and the best weight of 0.5 a t^2 in a position forecast is ~0.3-0.5 at 0.5 s
        # and ~0.1-0.2 at 1 s, so more than half of it is noise. Shorter windows are noisier, longer ones lag the
        # start of a run. Kept raw here; a consumer decides how much of it to trust.
        # All real points, PFF's estimated off-camera positions too, as for the velocity. Those are smooth by
        # construction and the curvature of a model's path is not the player's: with them the median |a| halves
        # and the forecast gain vanishes. a_estimated_share (and is_visible) say how much of the window is such
        # positions; a consumer decides. accel_visible_only = True: NaN off camera instead (~3/4 of the rows).
        self.accel_window = 30
        self.accel_min_points = 10
        self.max_accel_ms2 = 15.0
        self.accel_visible_only = False

        # 1 = OLS slope (velocity at the window centroid; v_lag_s > 0).
        # 2 = quadratic derivative at the current frame (v_lag_s == 0, unbiased under
        #     constant acceleration, ~3x the variance). For sensitivity runs.
        self.velocity_order = 1

        # missing frames tolerated inside a window before the fit spans more time than
        # it claims to
        self.max_gap_frames = 6

        # the window must cover the time it claims to cover. Checked on the clock because
        # frame_id does not advance during a video dropout: a 139s hole leaves the frame
        # span nominal and is invisible to any frame-count test.
        self.max_elapsed_ratio = 1.5
        self.min_elapsed_ratio = 0.5

        # Physical sprint ceiling. Not calibrated on this data, and it does not need to
        # be: at 3-decimal precision the observed speed distribution tops out at ~11.97
        # m/s with a smooth decline (11.97, 11.64, 11.54, 11.50, ...), so 12.0 clears the
        # tail rather than clipping it. The 10-12 band behaves
        # like ordinary data — full windows, spread across 32 of 35 jerseys.
        self.max_speed_ms = 12.0

        # tolerance on the jump test, sized to the millimetre quantum
        self.jump_slack_m = 0.02

        # exact NTSC frame period: 29.97 Hz = 30000/1001
        self.frame_period_s = 1001 / 30000

        # A velocity can be absent for six distinct reasons. They are recorded separately
        # so that a downstream zero-fill cannot collapse "unknown" into "standing still".
        self.velocity_reasons = {
            0: 'ok',
            1: 'no_jersey',
            2: 'too_few_points',
            3: 'window_gap',
            4: 'degenerate_fit',
            5: 'over_max_speed',
            6: 'position_jump',
        }

        self.group_key = ['is_home_team', 'jersey', 'period']

        # Schema written to preprocessed_players/<game_id>.feather, in a fixed order:
        # join keys, geometry, motion, observability, then diagnostics. Declared here
        # rather than left implicit so that consumers can read a column subset by name
        # and so a rename upstream fails loudly at write time (see the check in
        # build_preprocessed_players) rather than 40 games into a run.
        #
        # x_smoothed / y_smoothed are not a feature. PFF's
        # smoother is bidirectional, so a smoothed position at frame t has already
        # consumed frames t+1 onward; using either as a model feature leaks the future
        # in the same way the smoothed ball does.
        self.preprocessed_players_columns = ['game_id', 'frame_id', 'period', 'is_home_team', 'jersey',
                                             'x', 'y', 'vx', 'vy', 'speed',
                                             'is_visible', 'confidence', 'is_real_point',
                                             'x_smoothed', 'y_smoothed',
                                             'v_lag_s', 'v_n_points', 'v_reason',
                                             # acceleration (m/s^2), NaN where the fit is not trusted
                                             'ax', 'ay', 'a_n_points', 'a_estimated_share',
                                             # share of the fit's weight on positions PFF ESTIMATED, not saw.
                                             # Those are anchored on the next sighting (the re-entry jump stays
                                             # ~0.2 m after 20 s off camera), so such a velocity is not causal.
                                             # A column, not a v_reason: a reason blanks the speed, and the
                                             # keeper anchor needs the keepers, who are mostly off camera.
                                             'v_estimated_share',
                                             ]

        # ---- goalkeeper anchor (build_attack_sides) ----
        # A keeper is on the pitch for the whole period: ~27,000 frames even in a short
        # extra-time half, so 5,000 is a wide margin that still excludes a substitute or
        # a briefly-tracked player who happens to post a low mean speed.
        self.min_keeper_frames = 5_000

        # the two keepers stand a pitch apart. Less than this and at least one anchor is
        # not a keeper, so the side is left unresolved rather than guessed.
        self.min_keeper_separation_m = 40.0

    @staticmethod
    def _json_to_list(path: Path) -> list[dict]:
        """Decompress one archive into a list of frame records."""
        records = []
        # orjson takes bytes, so the utf-8 decode is skipped
        with bz2.open(path, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    records.append(orjson.loads(line))
                except orjson.JSONDecodeError as e:
                    print(f"  skipping malformed line in {path.name}: {e}")

        return records

    def _parse_players(self, rec: dict, is_home_team: bool, frame_id: int) -> list[dict]:
        """Flatten one side's player list for a single frame.

        Smoothed coordinates are matched by jersey and carried alongside the unsmoothed
        pair. They are stored for diagnostics only — being bidirectionally filtered, they
        cannot be used as model features.
        """
        if is_home_team:
            raw_key, smoothed_key = 'homePlayers', 'homePlayersSmoothed'
        else:
            raw_key, smoothed_key = 'awayPlayers', 'awayPlayersSmoothed'

        raw = rec.get(raw_key) or []
        smoothed_by_jersey = {p.get("jerseyNum"): p for p in (rec.get(smoothed_key) or [])}

        rows = []
        for player in raw:
            jersey = player.get("jerseyNum")
            smoothed = smoothed_by_jersey.get(jersey, {})

            rows.append({
                "frame_id": frame_id,
                "is_home_team": is_home_team,
                "jersey": int(jersey) if jersey is not None else None,
                "is_visible": player.get('visibility') == "VISIBLE",
                "confidence": self.confidence_map.get(player.get('confidence')),
                "x": player.get("x"),
                "y": player.get("y"),
                "x_smoothed": smoothed.get("x"),
                "y_smoothed": smoothed.get("y"),
            })
        return rows

    def _parse_records(self, records: list[dict], game_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split raw frame records into a frame-level and a player-level table."""
        frame_rows, player_rows = [], []

        for rec in records:
            frame_num = rec.get("frameNum")

            balls = rec.get("balls") or []
            ball = balls[0] if balls else {}

            # the smoothed ball arrives as a bare object where the raw one is a list
            ball_smoothed = rec.get("ballsSmoothed") or {}
            if isinstance(ball_smoothed, list):
                ball_smoothed = ball_smoothed[0] if ball_smoothed else {}

            frame_rows.append({
                "game_id": game_id,
                "frame_id": frame_num,
                "period": rec.get("period"),
                "period_elapsed_time": rec.get("periodElapsedTime"),
                "period_game_clock_time": rec.get("periodGameClockTime"),
                "video_time_ms": rec.get("videoTimeMs"),

                "ball_x": ball.get("x"),
                "ball_y": ball.get("y"),
                "ball_z": ball.get("z"),
                # NB: False here means either "detected but estimated" or "no ball in the
                # frame at all". Read it together with ball_x, which is null in the
                # second case.
                "is_ball_visible": ball.get("visibility") == 'VISIBLE',
                "ball_x_smoothed": ball_smoothed.get("x"),
                "ball_y_smoothed": ball_smoothed.get("y"),
                "ball_z_smoothed": ball_smoothed.get("z"),
                "is_ball_visible_smoothed": ball_smoothed.get("visibility") == 'VISIBLE',
            })

            player_rows.extend(self._parse_players(rec, True, frame_num))
            player_rows.extend(self._parse_players(rec, False, frame_num))

        frames = pd.DataFrame(frame_rows)
        players = pd.DataFrame(player_rows)

        # PFF emits a frame once per possession event it belongs to, so ~0.03% of frames
        # appear 2-16 times. Only game_event_id / possession_event_id differ across the
        # copies, and neither is used downstream — events are anchored on the video clock,
        # not on PFF's frame tags, which lag the event by 1-2 frames. Dropping those
        # fields first makes the dedupe lossless rather than arbitrary.
        #
        # Unrelated to the position duplication handled in _mark_real_points, which
        # repeats a coordinate across consecutive DISTINCT frame_ids.
        frames = frames.drop_duplicates('frame_id', keep='first')
        players = players.drop_duplicates(['frame_id', 'is_home_team', 'jersey'], keep='first')

        # Every field validated here is load-bearing further down, and a null in any of
        # them fails silently rather than loudly: a missing clock produces a NaN velocity
        # indistinguishable from an occlusion, a missing frame_id breaks the join, and a
        # missing period merges rows from different halves into one grouping bucket —
        # which is exactly what the period key exists to prevent.
        if frames['video_time_ms'].isna().any():
            raise ValueError(f"game {game_id}: null video_time_ms — the join key must be complete")

        if frames['frame_id'].isna().any() or players['frame_id'].isna().any():
            raise ValueError(f"game {game_id}: null frame_id — the join key must be complete")

        if frames['period'].isna().any():
            raise ValueError(f"game {game_id}: null period — it is part of the velocity grouping key")

        return frames, players

    def _downcast(self, frames: pd.DataFrame, players: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Shrink dtypes without losing precision.

        float32 carries ~7 significant digits, so a 3-decimal pitch coordinate (±60m, 5
        significant digits) is exact. The round() is a guard against float representation
        noise, not a truncation. video_time_ms stays float64: it is the join key.
        """
        players["frame_id"] = players["frame_id"].astype("int32")
        players["jersey"] = players["jersey"].astype("Int16")
        players["confidence"] = players["confidence"].astype("Int8")
        players["is_home_team"] = players["is_home_team"].astype("bool")
        players["is_visible"] = players["is_visible"].astype("bool")
        for c in ("x", "y", "x_smoothed", "y_smoothed"):
            players[c] = players[c].round(self.coords_decimals).astype("float32")

        frames["game_id"] = frames["game_id"].astype("int32")
        frames["frame_id"] = frames["frame_id"].astype("int32")
        frames["period"] = frames["period"].astype("Int8")
        for c in ("ball_x", "ball_y", "ball_z", "ball_x_smoothed", "ball_y_smoothed", "ball_z_smoothed"):
            frames[c] = frames[c].round(self.coords_decimals).astype("float32")
        for c in ("period_elapsed_time", "period_game_clock_time"):
            frames[c] = frames[c].astype("float32")

        return frames, players

    def parse_json_files(self, game_ids: set[int] | None = None) -> None:
        """Parse every archive into per-game Feather files.

          tracking/frames/<game_id>.feather    one row per frame
          tracking/players/<game_id>.feather   one row per player-frame

        One game is held in memory at a time, so cost is flat in the number of games.
        Set is_overwrite=False to resume. Pass game_ids to restrict the run.
        """
        bz2_dir = Path(config.raw_data['pff']['tracking_zip'])
        out_dir = Path(config.data['pff']['tracking'])

        frames_dir = out_dir / "frames"
        players_dir = out_dir / "players"
        frames_dir.mkdir(parents=True, exist_ok=True)
        players_dir.mkdir(parents=True, exist_ok=True)

        paths = sorted(bz2_dir.glob("*.jsonl.bz2"))
        if not paths:
            raise FileNotFoundError(f"No .jsonl.bz2 files found in {bz2_dir}")

        if game_ids:
            wanted = {str(g) for g in game_ids}
            paths = [p for p in paths if p.name.split(".")[0] in wanted]

        for path in tqdm(paths, desc="Parsing games", unit="game"):
            game_id = int(path.name.split(".")[0])

            f_out = frames_dir / f"{game_id}.feather"
            p_out = players_dir / f"{game_id}.feather"

            if not self.is_overwrite and f_out.exists() and p_out.exists():
                tqdm.write(f"  game {game_id}: already exists, skipping")
                continue

            records = self._json_to_list(path)
            if not records:
                tqdm.write(f"  {path.name}: no records, skipping")
                continue

            frames, players = self._parse_records(records, game_id)
            frames, players = self._downcast(frames, players)

            save_feather(frames, f_out, compression_level=3)
            save_feather(players, p_out, compression_level=3)

            del records, frames, players

    @staticmethod
    def parse_frames() -> None:
        """Concatenate the per-game frame tables into one.

        Every frame is kept, not only the event-tagged ones: PFF tags frames with
        game_event_id 1-2 frames late, so the frame sitting at an event's video_time_ms
        is often untagged. Anchoring events on the shared clock needs the full grid.
        """
        frames_dir = Path(config.data['pff']['tracking']) / "frames"
        paths = sorted(frames_dir.glob("*.feather"))

        frames = pd.concat([pd.read_feather(p) for p in paths], ignore_index=True)

        dupes = frames.duplicated(['game_id', 'frame_id']).sum()
        if dupes:
            raise ValueError(f"{dupes} duplicate (game_id, frame_id) after concat")

        save_feather(frames, config.data['pff']['frames'], compression_level=3)
        print(f"{len(frames):,} frames from {len(paths)} games -> {config.data['pff']['frames']}")

    @staticmethod
    def _fit_window(offset: np.ndarray, pos_x: np.ndarray, pos_y: np.ndarray,
                    weight: np.ndarray, order: int) -> tuple:
        """Weighted normal equations for a local polynomial in u = t - t_n.

        Returns (dx/dt, dy/dt at u = 0, weight sum, determinant).

        Weight 0 excludes a point without removing it, so a window that is partly
        occluded or partly duplicated still fits on the points that survive; validity is
        then gated on the count. Solved in closed form rather than by lstsq — this runs
        over ~260M player-frames, where a per-row solve is not affordable.
        """
        w = weight.astype('float64')

        s0 = w.sum(axis=1)
        s1 = (w * offset).sum(axis=1)
        s2 = (w * offset ** 2).sum(axis=1)

        sx = (w * pos_x).sum(axis=1)
        sy = (w * pos_y).sum(axis=1)
        sux = (w * offset * pos_x).sum(axis=1)
        suy = (w * offset * pos_y).sum(axis=1)

        if order == 1:
            det = s0 * s2 - s1 ** 2
            safe = np.where(np.abs(det) < 1e-12, np.nan, det)
            return (s0 * sux - s1 * sx) / safe, (s0 * suy - s1 * sy) / safe, s0, det

        s3 = (w * offset ** 3).sum(axis=1)
        s4 = (w * offset ** 4).sum(axis=1)
        su2x = (w * offset ** 2 * pos_x).sum(axis=1)
        su2y = (w * offset ** 2 * pos_y).sum(axis=1)

        det = (s0 * (s2 * s4 - s3 ** 2)
               - s1 * (s1 * s4 - s3 * s2)
               + s2 * (s1 * s3 - s2 ** 2))
        safe = np.where(np.abs(det) < 1e-12, np.nan, det)

        def _slope(b0, b1, b2):
            # Cramer on the middle column gives a1, the derivative at u = 0
            return (s0 * (b1 * s4 - s3 * b2)
                    - b0 * (s1 * s4 - s3 * s2)
                    + s2 * (s1 * b2 - b1 * s2)) / safe

        return _slope(sx, sux, su2x), _slope(sy, suy, su2y), s0, det

    def _mark_real_points(self, players: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Flag frames carrying a new position, and discontinuities between them.

        A duplicate is an exact coordinate repeat of the previous frame within the same
        (side, jersey, period) run. Exact equality is the only usable test: the detection
        flags carry no signal about it — the zero-step share is 0.495-0.500 in every
        is_visible and confidence bucket alike.

        The jump threshold scales with the elapsed time between consecutive real points
        rather than a nominal frame period, because that interval varies: a fixed bound
        rejects fast running across a duplicated pair while still admitting a genuine
        discontinuity after a dropout. What it must catch is the metre-scale single-step
        tail, which is jersey re-assignment rather than motion.
        """
        grp = players.groupby(self.group_key, sort=False, dropna=False)

        # NaN on the first row of a run compares False, so a run never opens on a
        # duplicate — which is the intended reading
        is_duplicate = (players['x'] == grp['x'].shift(1)) & (players['y'] == grp['y'].shift(1))
        is_real = (~is_duplicate).to_numpy()

        real = players.loc[is_real]
        real_grp = real.groupby(self.group_key, sort=False, dropna=False)

        step = np.hypot(real['x'] - real_grp['x'].shift(1),
                        real['y'] - real_grp['y'].shift(1))
        elapsed = (real['video_time_ms'] - real_grp['video_time_ms'].shift(1)) / 1000.0

        limit = self.max_speed_ms * elapsed + self.jump_slack_m
        is_jump = (step > limit).reindex(players.index, fill_value=False).to_numpy()

        return is_real, is_jump

    def _add_velocity(self, players: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
        """Attach causal per-player velocity, fitted over non-duplicated positions only.

        Duplicated frames carry weight 0. This is not a matter of them adding nothing: a
        point holding the SAME position at a LATER u pulls the fitted slope toward zero,
        so including them halves every velocity in the dataset.

        Timing is causal — the window ends at the current frame and never reaches
        forward — but the order-1 estimate describes the weighted window centroid rather
        than its right edge. v_lag_s carries that offset per row; velocity_decay_s pulls it
        toward the current frame. It matters most for a player accelerating into a run,
        which is exactly the receiver movement that carries intention.

        `period` joins the grouping key so a window cannot straddle a half boundary:
        teams change ends, and the extra-time boundary carries PFF's clock bug.

        Output columns: vx, vy, speed, v_lag_s, v_n_points, v_reason, v_estimated_share,
        is_real_point.
        Example: seen for the last 3 real points after 5 s off camera -> v_estimated_share ~0.04;
        off camera now -> 1.0.
        Coordinates stay on the unrotated pitch frame — the attack-direction flip happens
        at consumption, next to the other geometry.
        """
        clock = frames[['frame_id', 'video_time_ms', 'period']]
        players = players.merge(clock, on='frame_id', how='left', validate='m:1')

        n_no_clock = players['video_time_ms'].isna().sum()
        if n_no_clock:
            raise ValueError(f"{n_no_clock} player-frames have no video clock — "
                             f"frames/ and players/ disagree on frame_id coverage")

        players = players.sort_values(['is_home_team', 'jersey', 'period', 'frame_id'])

        is_real, is_jump = self._mark_real_points(players)
        players['is_real_point'] = is_real
        players['_is_jump'] = is_jump

        # dropna=False keeps rows whose jersey never resolved, so they surface as an
        # explicit v_reason rather than silently leaving the grouping
        grp = players.groupby(self.group_key, sort=False, dropna=False)
        window = self.velocity_window + 1

        def _stack(column: str) -> np.ndarray:
            """(n_rows, window); column j holds the value j frames back, column 0 is t_n."""
            return np.column_stack([grp[column].shift(j).to_numpy(dtype='float64')
                                    for j in range(window)])

        time = _stack('video_time_ms') / 1000.0
        pos_x = _stack('x')
        pos_y = _stack('y')
        frame = _stack('frame_id')
        real = _stack('is_real_point') > 0.5
        jump = _stack('_is_jump') > 0.5
        visible = _stack('is_visible') > 0.5

        # u = t - t_n, so u = 0 is the current frame and a1 is the derivative there
        offset = time - time[:, [0]]

        is_finite = np.isfinite(offset) & np.isfinite(pos_x) & np.isfinite(pos_y)
        used = is_finite & real
        weight = used.astype('float64')

        offset = np.where(is_finite, offset, 0.0)
        pos_x = np.where(is_finite, pos_x, 0.0)
        pos_y = np.where(is_finite, pos_y, 0.0)

        # offset <= 0: the current frame weighs 1, older points decay
        if self.velocity_decay_s is not None:
            weight = weight * np.exp(offset / self.velocity_decay_s)

        v_x, v_y, weight_sum, det = self._fit_window(offset, pos_x, pos_y, weight, self.velocity_order)
        speed = np.hypot(v_x, v_y)

        # points, not weights: the validity tests below count observations
        n_points = used.sum(axis=1)

        if self.velocity_order == 1:
            lag_s = -((weight * offset).sum(axis=1) / np.where(weight_sum > 0, weight_sum, 1.0))
        else:
            lag_s = np.zeros(len(players))

        estimated_share = (weight * ~visible).sum(axis=1) / np.where(weight_sum > 0, weight_sum, 1.0)

        # ---- validity; later codes take precedence over earlier ones ----
        reason = np.zeros(len(players), dtype='int8')

        # rows opening a group carry no weighted point at all, giving an all-NaN slice.
        # The n_points test below catches them; the warning itself is noise.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            oldest_time = np.nanmin(np.where(used, offset, np.nan), axis=1)
            oldest_frame = np.nanmin(np.where(used, frame, np.nan), axis=1)

        elapsed = -oldest_time
        span = frame[:, 0] - oldest_frame
        nominal = self.velocity_window * self.frame_period_s

        min_points = self.velocity_order + 2
        reason = np.where(n_points < min_points, 2, reason)

        # both the frame span and the elapsed clock are checked: a video dropout leaves
        # the span nominal, and a frame-counter restart would leave the clock nominal
        is_gap = ((span > self.velocity_window + self.max_gap_frames)
                  | (span < min_points - 1)
                  | (elapsed > nominal * self.max_elapsed_ratio)
                  | (elapsed < nominal * self.min_elapsed_ratio))
        reason = np.where(is_gap, 3, reason)

        reason = np.where(np.abs(det) < 1e-12, 4, reason)
        reason = np.where(speed > self.max_speed_ms, 5, reason)

        # a discontinuity anywhere in the window contaminates the fit even when the
        # resulting speed looks ordinary — a swap between two players standing three
        # metres apart reads as a legitimate run
        has_jump = (jump & is_finite).any(axis=1)
        reason = np.where(has_jump & (reason == 0), 6, reason)

        # an unresolved jersey makes the whole group key meaningless, so it outranks
        # every other diagnosis
        reason = np.where(players['jersey'].isna().to_numpy(), 1, reason)

        is_ok = reason == 0
        players['vx'] = np.where(is_ok, v_x, np.nan).round(self.coords_decimals).astype('float32')
        players['vy'] = np.where(is_ok, v_y, np.nan).round(self.coords_decimals).astype('float32')
        players['speed'] = np.where(is_ok, speed, np.nan).round(self.coords_decimals).astype('float32')
        players['v_lag_s'] = np.where(is_ok, lag_s, np.nan).round(3).astype('float32')
        players['v_n_points'] = n_points.astype('int8')
        players['v_estimated_share'] = np.where(is_ok, estimated_share, np.nan).round(3).astype('float32')

        # np.where returns int64 whenever any branch is a Python int, so the accumulated
        # `reason` is pinned back to int8 explicitly rather than left to inference
        players['v_reason'] = reason.astype('int8')

        # both arrive as numpy bool arrays, but is_visible can carry object dtype out of
        # the parse if `visibility` was ever absent; pinned here so the written schema is
        # identical across games
        players['is_real_point'] = players['is_real_point'].astype('bool')
        players['is_visible'] = players['is_visible'].astype('bool')

        shares = pd.Series(reason).value_counts(normalize=True).sort_index()
        report = ', '.join(f'{self.velocity_reasons[k]} {v:.3%}' for k, v in shares.items())
        tqdm.write(f"  velocity: {report} | real {players['is_real_point'].mean():.1%}, "
                   f"median n_used {np.median(n_points):.0f}, "
                   f"mostly on estimated positions {(players['v_estimated_share'] > 0.5).mean():.1%}, "
                   f"median speed {np.nanmedian(players['speed']):.2f} m/s")

        players = self._add_acceleration(players)

        players = players.drop(columns=['video_time_ms', '_is_jump']).reset_index(drop=True)

        return players

    def _add_acceleration(self, players: pd.DataFrame, chunk: int = 400_000) -> pd.DataFrame:
        """Causal acceleration: the second derivative of a quadratic through the window, ax, ay in m/s^2.

        players: sorted by the group key and frame_id, with video_time_ms, is_real_point, _is_jump, v_reason.
        The window is the last accel_window rows of the same group; only real points carry a weight.
        NaN where: fewer than accel_min_points real points, a jump inside the window, the window spans more than
        max_elapsed_ratio of its nominal time (a video dropout), the velocity of the row is not trusted, or
        |a| > max_accel_ms2.
        Example: a player starting from rest at 3 m/s^2 along x, seen for the last second -> ax ~3, ay ~0.
        """
        group = players.groupby(self.group_key, sort=False, dropna=False).ngroup().to_numpy()
        time = players['video_time_ms'].to_numpy(dtype='float64') / 1000.0
        pos_x = players['x'].to_numpy(dtype='float64')
        pos_y = players['y'].to_numpy(dtype='float64')
        weight = (players['is_real_point'].to_numpy() & np.isfinite(pos_x) & np.isfinite(pos_y)
                  & (players['is_visible'].astype(bool).to_numpy() if self.accel_visible_only else True)).astype('float64')
        jump = players['_is_jump'].to_numpy().astype('float64')
        estimated = (~players['is_visible'].astype(bool).to_numpy()).astype('float64')

        window = self.accel_window
        pad = window - 1
        n = len(players)

        def _padded(values: np.ndarray, fill: float) -> np.ndarray:
            return np.concatenate([np.full(pad, fill), values])

        group_p = _padded(group.astype('float64'), -1.0)
        time_p, x_p, y_p = _padded(time, 0.0), _padded(np.nan_to_num(pos_x), 0.0), _padded(np.nan_to_num(pos_y), 0.0)
        weight_p, jump_p, estimated_p = _padded(weight, 0.0), _padded(jump, 0.0), _padded(estimated, 0.0)

        a_x = np.full(n, np.nan)
        a_y = np.full(n, np.nan)
        n_points = np.zeros(n, dtype='int16')
        share = np.full(n, np.nan)

        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            rows = slice(lo, hi + pad)

            same = np.lib.stride_tricks.sliding_window_view(group_p[rows], window) == group[lo:hi, None]
            u = np.lib.stride_tricks.sliding_window_view(time_p[rows], window) - time[lo:hi, None]
            w = np.lib.stride_tricks.sliding_window_view(weight_p[rows], window) * same
            u = np.where(same, u, 0.0)
            px = np.lib.stride_tricks.sliding_window_view(x_p[rows], window)
            py = np.lib.stride_tricks.sliding_window_view(y_p[rows], window)

            s0 = w.sum(axis=1)
            s1 = (w * u).sum(axis=1)
            s2 = (w * u ** 2).sum(axis=1)
            s3 = (w * u ** 3).sum(axis=1)
            s4 = (w * u ** 4).sum(axis=1)
            det = s0 * (s2 * s4 - s3 ** 2) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 ** 2)
            safe = np.where(np.abs(det) < 1e-12, np.nan, det)

            def _curvature(p: np.ndarray) -> np.ndarray:
                b0, b1, b2 = (w * p).sum(axis=1), (w * u * p).sum(axis=1), (w * u ** 2 * p).sum(axis=1)
                # Cramer on the last column: a2, the coefficient of u^2
                a2 = (s0 * (s2 * b2 - b1 * s3) - s1 * (s1 * b2 - b1 * s2) + b0 * (s1 * s3 - s2 ** 2)) / safe
                return 2.0 * a2

            ax, ay = _curvature(px), _curvature(py)

            elapsed = -np.where(w > 0, u, 0.0).min(axis=1)
            nominal = (window - 1) * self.frame_period_s
            has_jump = (np.lib.stride_tricks.sliding_window_view(jump_p[rows], window) * same).sum(axis=1) > 0

            is_ok = ((s0 >= self.accel_min_points) & ~has_jump & (elapsed <= nominal * self.max_elapsed_ratio)
                     & (np.hypot(ax, ay) <= self.max_accel_ms2))

            a_x[lo:hi] = np.where(is_ok, ax, np.nan)
            a_y[lo:hi] = np.where(is_ok, ay, np.nan)
            n_points[lo:hi] = s0.astype('int16')
            share[lo:hi] = np.where(is_ok, (w * np.lib.stride_tricks.sliding_window_view(estimated_p[rows], window)).sum(axis=1)
                                    / np.where(s0 > 0, s0, 1.0), np.nan)

        is_velocity_ok = players['v_reason'].to_numpy() == 0
        players['ax'] = np.where(is_velocity_ok, a_x, np.nan).round(self.coords_decimals).astype('float32')
        players['ay'] = np.where(is_velocity_ok, a_y, np.nan).round(self.coords_decimals).astype('float32')
        players['a_n_points'] = n_points.astype('int8')
        players['a_estimated_share'] = np.where(is_velocity_ok, share, np.nan).round(3).astype('float32')

        magnitude = np.hypot(players['ax'], players['ay'])
        tqdm.write(f"  acceleration: trusted {np.isfinite(players['ax']).mean():.1%} of the rows "
                   f"(velocity trusted {is_velocity_ok.mean():.1%}), median |a| {np.nanmedian(magnitude):.2f}, "
                   f"p95 {np.nanpercentile(magnitude, 95):.2f} m/s^2")

        return players

    def build_preprocessed_players(self, game_ids: set[int] | None = None) -> None:
        """Attach velocities to every per-game player table.

        Kept separate from parse_json_files so that changing the velocity parameters does
        not force a re-decompress of every archive. One game in memory at a time.

        `period` is retained in the output: velocity quality varies sharply by period
        (extra time runs 4-5x the regular-time rejection rate), and downstream consumers
        need to be able to condition on it.

        The output is selected down to preprocessed_players_columns before writing, so
        every game carries the same schema in the same order. The missing-column check
        turns a rename upstream into an immediate failure rather than a KeyError forty
        games into a run, after half the directory has been written under the old schema.
        """
        tracking = Path(config.data['pff']['tracking'])
        players_dir = tracking / 'players'
        frames_dir = tracking / 'frames'
        out_dir = Path(config.data['pff']['preprocessed_players'])
        out_dir.mkdir(parents=True, exist_ok=True)

        paths = sorted(players_dir.glob('*.feather'))
        if game_ids:
            wanted = {str(g) for g in game_ids}
            paths = [p for p in paths if p.stem in wanted]

        for path in tqdm(paths, desc="velocities", unit="game"):
            game_id = int(path.stem)

            out_path = out_dir / f'{game_id}.feather'
            if not self.is_overwrite and out_path.exists():
                continue

            players = pd.read_feather(path)
            frames = pd.read_feather(frames_dir / f'{game_id}.feather',
                                     columns=['frame_id', 'video_time_ms', 'period'])

            # the keeper stubs stay as PFF gives them; the imputation of the
            # network goes on top
            players = self._add_velocity(players, frames)

            # int32 to match frames['game_id']; a dtype mismatch against the events table
            # produces a silently empty join rather than an error
            players['game_id'] = np.int32(game_id)

            missing = set(self.preprocessed_players_columns) - set(players.columns)
            if missing:
                raise ValueError(f"game {game_id}: missing output columns {sorted(missing)}")

            players = players[self.preprocessed_players_columns]

            save_feather(players, out_path, compression_level=3)
            del players, frames

    def _keeper_anchor(self, players: pd.DataFrame) -> dict[tuple[int, bool], tuple[float, int, int]]:
        """Locate each side's goalkeeper per period and return (mean_x, jersey, n_frames).

        The keeper holds station at his own goal while everyone else covers ground, so
        within a (period, side) he is the minimum of mean speed, and his mean x names the
        end his team defended. Only valid velocities are used, since an unfiltered mean
        speed would be dragged by tracking artifacts.
        """
        ok = players[players['v_reason'] == 0]

        anchors = {}
        for (period, is_home), group in ok.groupby(['period', 'is_home_team'], observed=True):
            by_jersey = group.groupby('jersey', observed=True).agg(
                mean_speed=('speed', 'mean'),
                mean_x=('x', 'mean'),
                n=('x', 'size'))
            by_jersey = by_jersey[by_jersey['n'] >= self.min_keeper_frames]
            if by_jersey.empty:
                continue

            jersey = by_jersey['mean_speed'].idxmin()
            anchors[(int(period), bool(is_home))] = (float(by_jersey.loc[jersey, 'mean_x']),
                                                     int(jersey),
                                                     int(by_jersey.loc[jersey, 'n']))
        return anchors

    def build_attack_sides(self, game_ids: set[int] | None = None) -> pd.DataFrame:
        """Derive which end each team defended, per (game_id, period), from tracking.

        Written to attack_sides.feather and consumed by EventsPreprocessing._attack_sign
        in place of the meta flags, which are kept as a cross-check.
        Regular time agrees everywhere it was checked. In the extra time of 10506 and 10517
        the two disagree and the keeper anchor is the wrong one (shots and crosses would sit
        at the own goal): EventsPreprocessing.mirrored_attack_sides flips these periods.

        `is_home_left` names the side of the HOME GOAL, matching the convention the meta
        flags use and the sign convention in _attack_sign. Note it is stated PER PERIOD,
        not per block: a half-parity term on top of it would invert every second half.

        Rows whose anchor cannot be resolved are emitted with is_home_left = NA rather
        than guessed. A confident wrong side mirrors every geometric feature in the
        period, which is far worse than a null that propagates and drops out.
        """
        out_dir = Path(config.data['pff']['preprocessed_players'])
        paths = sorted(out_dir.glob('*.feather'))
        if game_ids:
            wanted = {str(g) for g in game_ids}
            paths = [p for p in paths if p.stem in wanted]

        if not paths:
            raise FileNotFoundError(f"no preprocessed players in {out_dir}")

        rows = []
        for path in tqdm(paths, desc="Attack sides", unit="game"):
            game_id = int(path.stem)
            players = pd.read_feather(path, columns=['period', 'is_home_team', 'jersey',
                                                     'x', 'speed', 'v_reason'])
            anchors = self._keeper_anchor(players)

            for period in sorted({p for p, _ in anchors} | set(players['period'].dropna().unique())):
                home = anchors.get((int(period), True))
                away = anchors.get((int(period), False))

                is_home_left, separation = pd.NA, np.nan
                if home is not None and away is not None:
                    separation = abs(home[0] - away[0])
                    if separation >= self.min_keeper_separation_m:
                        is_home_left = bool(home[0] < away[0])

                rows.append({
                    'game_id': game_id,
                    'period': int(period),
                    'is_home_left': is_home_left,
                    'home_keeper_x': home[0] if home else np.nan,
                    'away_keeper_x': away[0] if away else np.nan,
                    'keeper_separation_m': separation,
                    'home_keeper_jersey': home[1] if home else pd.NA,
                    'away_keeper_jersey': away[1] if away else pd.NA,
                    'home_keeper_frames': home[2] if home else pd.NA,
                    'away_keeper_frames': away[2] if away else pd.NA,
                })

        sides = pd.DataFrame(rows)
        sides['is_home_left'] = sides['is_home_left'].astype('boolean')
        sides['period'] = sides['period'].astype('Int8')

        unresolved = sides['is_home_left'].isna()
        if unresolved.any():
            print(f"\nunresolved side in {unresolved.sum()} of {len(sides)} game-periods:")
            print(sides.loc[unresolved, ['game_id', 'period', 'keeper_separation_m',
                                         'home_keeper_frames', 'away_keeper_frames']].to_string(index=False))

        # Teams change ends between the two halves of a block, so consecutive periods must
        # disagree. A repeat means one of the two anchors picked the wrong player.
        for block in ((1, 2), (3, 4)):
            pair = (sides[sides['period'].isin(block)]
                    .pivot(index='game_id', columns='period', values='is_home_left')
                    .dropna())
            if pair.empty:
                print(f"\nperiods {block[0]}/{block[1]}: no game has both resolved")
                continue

            same = pair[pair[block[0]] == pair[block[1]]]
            status = f"{len(same)} anomalous" if len(same) else "all swapped correctly"
            print(f"\nperiods {block[0]}/{block[1]}: {len(pair)} game(s) comparable, {status}")
            if len(same):
                print(f"  did NOT swap ends: {sorted(same.index)}")

        print("\nkeeper frames used, by period:")
        print(sides.groupby('period')[['home_keeper_frames', 'away_keeper_frames']]
              .agg(['min', 'median']))

        save_feather(sides, config.data['pff']['attack_sides'])
        print(f"\n{len(sides)} game-periods -> {config.data['pff']['attack_sides']}")

        return sides
