# The target of the pass end point

The network learns to forecast where a pass was meant to go. The data do not have this point: they say who the pass was
for, but not where he was expected to take the ball. When a pass is intercepted, the ball does not even get there. So we
build the point ourselves, in the same way for complete and failed passes.

The idea: the receiver keeps running while the ball flies, so the pass goes to where he will be when it arrives.

```
flight time = distance from the passer to the receiver / speed of the ball
base point  = location of the receiver + his velocity * flight time
pass point  = base point + correction
```

<img src="pass_point.png" width="640" alt="The pass of Enzo Fernández to Julián Álvarez, Argentina - Croatia, 2022">

**A real example.** Argentina against Croatia, the semi-final of the 2022 World Cup, minute 32. Enzo Fernández plays a high
ball behind the defence to Julián Álvarez, who is 16.1 m away and runs forward at 6.3 m/s. The ball flies 16.1 m at
14 m/s, that is 1.15 s. In this time Álvarez runs 7.3 m: this is the base point (white). He speeds up to reach a ball
played ahead of him, so the correction adds another 7.7 m (orange), and the star is the target. The goalkeeper brought
him down, and Messi scored the penalty. The players stand where the tracking has them at the moment of the forecast;
the goalkeeper (hollow) was outside the camera view, we placed him by hand.

The code is `StatsBombLabels.pass_target` in `labels.py`, the step `pass_target` of `run_dataset.sh`.

## Step by step

1. **Who the pass is for.** The recipient named by StatsBomb. If StatsBomb has none, the target named by PFF.
2. **Where he is and how he runs.** The locations of the passer and of the receiver, in metres, with the attack going to
   the right. They are taken 0.2 s before the time of the pass in StatsBomb, at the last frame the network sees: the
   annotator often marks a pass a little after the kick. If the receiver is outside the camera view, we take the estimate
   of PFF; it is used for this target only, not as an input of the final model. The velocity of the receiver is how far he moved over the last 6 frames (0.2 s), divided by that time. If
   his track is shorter, the velocity is zero.
3. **How long the ball flies.** The distance between the two divided by an average speed of the ball, at most 1.5 s. The
   speed depends on the height of the pass in StatsBomb: 18 m/s along the ground, 17 for a low pass, 14 for a high one
   (18 if the height is unknown).
4. **Base point.** The receiver's location plus his velocity times the flight time.
5. **Correction.** The base point assumes that he runs straight at a constant speed. Players speed up, slow down and turn
   towards the ball, so a model learns how far the base point usually misses (see below).
6. **Pass point.** The base point plus the correction, stored relative to the passer. A pass has no target if its
   receiver is unknown or has no track, or if the point is far off the pitch (over 75 m to the side or 90 m away).

## The correction

Two LightGBM regressions, one for x and one for y. They predict the gap between the base point and the point where the
receiver really took the ball.

- **Trained on** the passes where we know that point: the next event on the ball belongs to the receiver and comes within
  3 s. This leaves out the balls that bounced or rolled on, and most of the passes over 40 m.
- **Applied to** all passes, failed ones too.
- **Features:** the vector from the passer to the receiver, its length and angle; the flight time; the location, velocity
  and speed of the receiver; the cosine of the angle between his run and the pass; whether the camera sees him; the
  height of the pass; whether it is a header.
- **Training:** 8 folds by match, so every pass is corrected by a model that did not see its match. Of the
  seven training folds, six fit the trees and one stops them (no gain for 200 trees).
- **Parameters:** Huber loss, up to 3,000 trees, learning rate 0.03, 31 leaves, at least 50 passes in a leaf, L2 penalty
  10, 80% of the rows and of the features for each tree, 63 bins.

On the 43 thousand passes where the true point is known, the base point misses by 5.3 m on average (median 3.9 m), and
with the correction by 4.8 m (median 3.5 m).

The height of the pass and the correction are used only to build the target. The network does not get them as input.
