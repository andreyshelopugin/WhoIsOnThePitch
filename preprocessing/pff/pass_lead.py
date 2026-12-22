import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import config
from utils.functions import save_feather


class PassLead(object):
    """A learned lead for the pass target: where the intended receiver takes the ball, against the straight-run formula.

    The formula of IntentionPreprocessor._pass_targets (receiver + velocity * nominal flight time) misses the
    reception by 1.8 m in the median but by 6-8 m behind the run on through balls and balls over the top.
    The gap reception - formula is learned on clean receptions of completed
    passes: the target takes the ball himself on the next row and keeps his run (turn < 45 degrees, or he
    stood at both moments). A receiver who turns to the ball adapts to the pass, his reception is not the
    intention. Huber loss, dx and dy.
    Out of fold by game: every pass, the failed ones included, gets the correction of a model that never saw its
    game, so the target does not fit itself. Measured: -0.19 m mean miss on all passes,
    -4.1 m on through balls, -4.4 m over the top.
    The features look at the pass itself (type, ball height, body part): this defines the target, it is not an
    input of the intention models.
    Example: through ball, receiver at (30, -5) running 7 m/s forward -> formula (39, -5), correction (+5, 0).
    """

    def __init__(self):

        # IntentionPreprocessor
        self.pass_ball_speed = {'STANDARD_PASS': 18.0, 'THROUGH_BALL': 20.0, 'OVER_THE_TOP': 15.0, 'CUTBACK': 17.0,
                                'CREATES_CONTEST': 14.0, 'FLICK_ON': 15.0, 'DRILLED': 19.0, 'INSWINGER': 16.0,
                                'OUTSWINGER': 16.0, 'PLACED': 16.0, 'FLOATED': 13.0}
        self.default_ball_speed = 18.0
        self.max_flight_time = 1.5

        self.useless_events = ['PERIOD_END', 'BALL_HITS_WOODWORK_OR_CORNER_FLAG', 'PLAYER_ON', 'PLAYER_OFF']

        self.clean_turn_degrees = 45.0
        self.standing_speed = 1.0

        self.n_folds = 8

        self.params = {
            'objective': 'huber',
            'n_estimators': 3000,
            'learning_rate': 0.03,
            'num_leaves': 31,
            'min_child_samples': 50,
            'reg_lambda': 10.0,
            'colsample_bytree': 0.8,
            'subsample': 0.8,
            'subsample_freq': 1,
            'max_bin': 63,
            'verbose': -1,
            # the same trees on every run: the threads do not change the order of the sums
            'deterministic': True,
            'force_row_wise': True,
        }

        self.keys = ['game_id', 'period', 'event_time', 'event_id', 'player_id']

        self.columns = self.keys + ['sequence', 'event', 'pass_type', 'pass_outcome', 'target_player_id',
                                    'ball_height', 'body_part', 'target_facing', 'is_target_visible',
                                    'actor_x_norm', 'actor_y_norm', 'actor_x_frame_norm', 'actor_y_frame_norm',
                                    'actor_v_x_norm', 'actor_v_y_norm',
                                    'target_x_norm', 'target_y_norm', 'target_v_x_norm', 'target_v_y_norm']

        self.cat_features = ['pass_type', 'ball_height', 'body_part', 'target_facing']

        self.features = ['release', 'release_angle', 'release_dx', 'release_dy', 'flight',
                         'target_x_norm', 'target_y_norm', 'target_v_x_norm', 'target_v_y_norm', 'target_speed',
                         'run_vs_pass', 'is_target_visible'] + self.cat_features

    def _passes(self) -> pd.DataFrame:
        """Passes with a PFF target and the formula; reception and turn where the target takes the ball next."""
        events = pd.read_feather(config.data['pff']['preprocessed_events'], columns=self.columns)

        events = (events
                  .loc[~events['event'].isin(self.useless_events)]
                  .sort_values(['game_id', 'period', 'event_time', 'sequence', 'event_id'])
                  .reset_index(drop=True))

        is_same_period = ((events['game_id'].shift(-1) == events['game_id'])
                          & (events['period'].shift(-1) == events['period']))

        for column, source in [('next_player_id', 'player_id'), ('next_x', 'actor_x_frame_norm'),
                               ('next_y', 'actor_y_frame_norm'), ('next_v_x', 'actor_v_x_norm'),
                               ('next_v_y', 'actor_v_y_norm')]:
            events[column] = np.where(is_same_period, events[source].shift(-1), np.nan)

        passes = events[events['pass_outcome'].notna()
                        & events[['target_x_norm', 'target_y_norm', 'actor_x_norm', 'actor_y_norm']].notna().all(axis=1)
                        ].reset_index(drop=True)

        passes['release_dx'] = passes['target_x_norm'] - passes['actor_x_norm']
        passes['release_dy'] = passes['target_y_norm'] - passes['actor_y_norm']
        passes['release'] = np.hypot(passes['release_dx'], passes['release_dy'])
        passes['release_angle'] = np.arctan2(passes['release_dy'], passes['release_dx'])

        passes['target_speed'] = np.hypot(passes['target_v_x_norm'], passes['target_v_y_norm'])
        run_angle = np.arctan2(passes['target_v_y_norm'], passes['target_v_x_norm'])
        passes['run_vs_pass'] = np.cos(run_angle - passes['release_angle'])

        nominal = passes['pass_type'].map(self.pass_ball_speed).fillna(self.default_ball_speed)
        passes['flight'] = np.clip(passes['release'] / nominal, 0, self.max_flight_time)

        passes['formula_x'] = passes['target_x_norm'] + passes['target_v_x_norm'].fillna(0) * passes['flight']
        passes['formula_y'] = passes['target_y_norm'] + passes['target_v_y_norm'].fillna(0) * passes['flight']

        passes['residual_x'] = passes['next_x'] - passes['formula_x']
        passes['residual_y'] = passes['next_y'] - passes['formula_y']

        speed_reception = np.hypot(passes['next_v_x'], passes['next_v_y'])
        product = (passes['target_speed'] * speed_reception).where(lambda d: d > 0)
        cos_turn = (passes['target_v_x_norm'] * passes['next_v_x'] + passes['target_v_y_norm'] * passes['next_v_y']) / product
        turn = np.degrees(np.arccos(cos_turn.clip(-1, 1)))

        is_standing = (passes['target_speed'] < self.standing_speed) & (speed_reception < self.standing_speed)

        passes['is_clean_reception'] = ((passes['pass_outcome'] == 'COMPLETE')
                                        & (passes['next_player_id'] == passes['target_player_id'])
                                        & passes[['next_x', 'next_y']].notna().all(axis=1)
                                        & (is_standing | (turn < self.clean_turn_degrees)))

        for c in self.cat_features:
            passes[c] = passes[c].astype('category')

        passes['is_target_visible'] = passes['is_target_visible'].astype('float64')

        return passes

    def transform(self) -> pd.DataFrame:
        """Out-of-fold correction for every pass; written next to preprocessed_events."""
        passes = self._passes()

        # broken tracking (TrackingConsistency): the receiver's track belongs to someone else, not a lead to learn
        consistency = pd.read_feather(config.data['pff']['tracking_consistency'])
        broken_game_ids = consistency.loc[consistency['is_broken'], 'game_id'].unique()

        is_clean = (passes['is_clean_reception'] & ~passes['game_id'].isin(broken_game_ids)).to_numpy()

        print(f'{len(passes):,} passes with a target, {is_clean.sum():,} clean receptions to learn from '
              f'(broken tracking left out: {len(broken_game_ids)} games)')

        callbacks = [lgb.early_stopping(200, verbose=False)]
        correction = {axis: np.full(len(passes), np.nan) for axis in ('x', 'y')}

        folds = GroupKFold(n_splits=self.n_folds).split(passes, groups=passes['game_id'])

        for fold, (train_index, test_index) in enumerate(folds):
            train = passes.iloc[train_index[is_clean[train_index]]]
            test = passes.iloc[test_index]

            # early stopping on one game fold of the training part
            fit_index, valid_index = next(GroupKFold(n_splits=self.n_folds - 1).split(train, groups=train['game_id']))
            train, valid = train.iloc[fit_index], train.iloc[valid_index]

            for axis in ('x', 'y'):
                X_train, y_train = train[self.features], train[f'residual_{axis}']
                X_valid, y_valid = valid[self.features], valid[f'residual_{axis}']

                model = lgb.LGBMRegressor(**self.params)
                model.fit(X_train, y_train, eval_X=X_valid, eval_y=y_valid, callbacks=callbacks, categorical_feature=self.cat_features)
                correction[axis][test_index] = model.predict(test[self.features], num_iteration=model.best_iteration_)

            print(f'fold {fold}: {model.best_iteration_} trees', flush=True)

        passes['pass_lead_x'] = correction['x']
        passes['pass_lead_y'] = correction['y']

        miss_formula = np.hypot(passes['residual_x'], passes['residual_y'])
        miss_corrected = np.hypot(passes['residual_x'] - passes['pass_lead_x'], passes['residual_y'] - passes['pass_lead_y'])

        print(pd.DataFrame({'type': passes['pass_type'].astype(object).fillna('nan'),
                            'formula': miss_formula, 'corrected': miss_corrected})[is_clean]
              .groupby('type')[['formula', 'corrected']].mean().round(2)
              .assign(passes=passes[is_clean].groupby(passes['pass_type'].astype(object).fillna('nan')).size()))

        output = passes[self.keys + ['pass_lead_x', 'pass_lead_y']]

        assert not output.duplicated(self.keys).any(), 'pass keys are not unique'

        save_feather(output, config.data['pff']['pass_lead'])

        return output
