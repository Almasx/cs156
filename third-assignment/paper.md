---
title: "Can Reinforcement Learning Fix My Bench Press?"
header-includes:
  - \usepackage{xcolor}
  - \usepackage{float}
  - \definecolor{cBlue}{HTML}{1D4ED8}
  - \definecolor{cTeal}{HTML}{0F766E}
  - \definecolor{cRed}{HTML}{B91C1C}
  - \definecolor{cOrange}{HTML}{C2410C}
  - \definecolor{cPurple}{HTML}{6D28D9}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhf{}
  - \fancyhead[R]{\thepage}
  - \renewcommand{\headrulewidth}{0pt}
  - \fancypagestyle{plain}{\fancyhf{}\fancyhead[R]{\thepage}\renewcommand{\headrulewidth}{0pt}}
  - \renewcommand{\maketitle}{\thispagestyle{fancy}\begin{center}\vspace*{1.6in}{\Large\bfseries Can Reinforcement Learning Fix My Bench Press?\par}\vspace{2\baselineskip}Minerva University\par CS156 Machine Learning\par Professor Watson\par December 17, 2026\par\end{center}\newpage\begin{center}{\Large\bfseries Can Reinforcement Learning Fix My Bench Press?\par}\end{center}\vspace{1\baselineskip}}
geometry: margin=1in
fontsize: 11pt
---

# 1. Question

I have logged every bench press set I have done since 2023. Near the end of that log my estimated one repetition maximum (1RM) sits at about 274 lb. I wanted to know whether a reinforcement learning (RL) agent could find a better bench press technique for my build than the textbook form. To try, I built a lifter model from my own log, put it inside a simple two dimensional bench simulator tuned to a public velocity dataset and to grip studies, and let several optimizers search over technique.

The answer is no. The learned technique has a lower simulated 1RM than the textbook technique (259.8 lb against 274.7 lb, both averaged over eight readiness quantiles), produces less mean power (295 W against 386 W), and gives slightly fewer repetitions at 215 lb (7.0 against 7.5). It earns a higher reward (0.383 against 0.103) only through the stress penalty I wrote into the reward. When I set that penalty to zero, the agent does find a technique with a simulated 1RM of 311 lb. That gain comes from geometry alone. In my simulator the 1RM depends only on touch point, path curvature, grip and speed cap, and the lowering time affects only fatigue and stress. The agent touches the bar at 0.068 m from the shoulder line instead of 0.08 m, which shortens the moment arm, the horizontal lever distance from a joint to the line of bar force, at no cost. The touch point is bounded at 0.05 m by my own choice, because a touch point on the shoulder line would give a moment arm of zero. I do not believe a 311 lb result from a model with that free lunch.

Figure 1 previews this trade off at chest touch for a 1.85 m lifter pressing 215 lb. The cross entropy method (CEM) technique on the right touches closer to the shoulders than the textbook technique on the left, which cuts shoulder torque from 78 to 48 N m while raising elbow torque from 110 to 136 N m. Because the simulator predicts repetitions, power and reward directly from these joint torques and bar speeds, shifting load off the shoulder is how the optimizer wins the reward.

So the main result is about method rather than lifting. RL finds what the model rewards. A strong optimizer exposes every weak spot of a weak simulator, and most of my work in this project went into finding those weak spots. Section 6 compares the lifter model with the class models from my earlier pipeline on real held out sets, which is the only place where a model meets real outcomes.

![Lifter at chest touch pressing 215 lb, textbook technique on the left and the CEM technique on the right. The dark charcoal linkage with open joint circles is the modelled arm (shoulder, upper arm, elbow, forearm, hand and bar), with segment lengths set to Winter (2009) fractions of stature (upper arm 0.186, forearm 0.146, hand 0.108). The light grey silhouette and bench are decorative, the accent dimension lines mark the horizontal shoulder and elbow moment arms, and the readouts show bar height, speed, power and per arm torques at that instant. An animated version is listed in Appendix B.](figs/stick_touch.png){width=100%}

# 2. Pipeline

The pipeline diagram below shows every step. My gym log feeds a lifter model of strength, repetitions and fatigue. A public bar velocity dataset and two grip width studies tune the mechanical part of the simulator. The optimizers propose techniques, the simulator returns a reward, and the end product is a technique leaderboard. Separately, the lifter model and the class models from my earlier pipeline predict repetitions on real bench sets.

![End to end pipeline.](figs/pipeline_diagram.png){width=100%}

# 3. Data

My log. After cleaning, the log holds 748 flat bench sets over 161 sessions. Of these, 562 are plain sets, 113 paused, 52 close grip and 21 tempo sets. Each row has date, load, repetitions and set order. The development split has 512 sets from 147 sessions, and the holdout split has 45 sets from 13 sessions starting on 5 July 2026. That holdout is the same window used as the final test in my earlier pipeline, so it was already opened once. No sets after 8 October 2026 exist yet, so I could not make a fresh holdout. My height is 1.85 m. I did not measure my shoulder joint distance, so I set it to 0.2135 of my height, which is 0.395 m, and I use a medium grip of 1.6 times that distance, about 0.63 m between the hands, as my average grip.

InertiaX Open VBT. This public dataset (CC BY 4.0) contains 8135 repetitions from 187 athletes over 965 sessions, recorded with a velocity sensor. After keeping flat bench repetitions with a valid range of motion and load, 1166 repetitions from 96 athletes remain, 259 of them first repetitions of a set. I use their mean concentric velocity at each relative load. One caution matters here. The dataset reports relative load $p$ as load divided by a 1RM that it estimates from velocity, and the Spearman correlation between $p$ and velocity is $-0.81$. Fitting my velocity curve to these points therefore partly refits the dataset's own velocity table.

Grip studies. Larsen, Gomo and van den Tillaar (2021) tested grips of 1.0, 1.4 and 1.7 times biacromial width and found 1RMs of 103.7, 108.9 and 109.8 kg with standard deviations near 25 kg, so the three grips are within noise of each other. Wagner et al. (1992) found grips of 165% and 200% of biacromial width strongest. I map biacromial width onto my shoulder joint distance one to one, which is an assumption because the two widths are not the same thing.

Close grip ratio. In 16 sessions where I did both plain and close grip sets, the ratio of close to plain estimated 1RM is 0.774 with a bootstrap interval of 0.686 to 0.832. This interval comes from resampling the 16 sessions with replacement many times, recomputing the ratio each time, and keeping the middle 95% of those refits.

# 4. Lifter model

The lifter model has three parts, all fitted on the development split.

Strength curve. Each set gives an Epley estimate $E = w(1 + r/30)$ for load $w$ and repetitions $r$ (Epley, 1985), which treats every extra repetition as adding about one thirtieth of the lifted weight to estimated one repetition capacity. A smoothing spline of session maximum $E$ over time gives the strength curve plotted below. It rises from 186.1 lb [178.0, 195.1] at the start of the log to 274.2 lb [269.0, 279.0] at the end, with session bootstrap intervals in brackets. The residual standard deviation of daily readiness around the curve is 0.0666 in log units.

Repetitions and fatigue. Repetitions to failure follow

$$ r = {\color{cBlue}a}\left(\frac{1}{p_{\text{eff}}} - 1\right)^{{\color{cTeal}b}}, \qquad p_{\text{eff}} = \frac{w}{E\,{\color{cRed}e^{-\phi V}}} $$

Here \textcolor{cBlue}{the scale parameter $a$} sets the repetition count at half of maximum strength, \textcolor{cTeal}{the exponent $b$} controls how sharply repetitions fall as load approaches 1RM, and \textcolor{cRed}{the fatigue decay $e^{-\phi V}$} lowers effective strength as prior bench volume $V$ (relative to $E$) builds up at rate $\phi$ during the session. A robust least squares fit, which down weights outlier sets instead of letting them dominate the squared error, gives $a = 12.69$ [10.57, 13.82], $b = 0.407$ [0.281, 0.456] and $\phi = 0.0112$ [0.0087, 0.0129].

![Strength curve (left) and repetition curve (right) from my log.](figs/strength_curve.png){width=48%} ![](figs/reps_curve.png){width=48%}

This model has no technique input. It knows load, readiness and fatigue only. Every technique effect in this paper comes from the simulator in Section 5, which no real data scores.

# 5. Simulator

## 5.1 Mechanics

The simulator has a side view and a front view, both drawn below. The upper arm and forearm lengths are $0.186H$ and $0.200H$. The bar starts at lockout and touches the chest at horizontal offset $x_t$. A technique is the action

$$ u = ({\color{cBlue}x_t},\; {\color{cTeal}J},\; {\color{cOrange}g},\; {\color{cRed}T_{\text{ecc}}},\; {\color{cPurple}v_{\max}}) $$

where \textcolor{cBlue}{$x_t$} is the horizontal chest touch point from the shoulder line, \textcolor{cTeal}{$J$} is the bar path curvature, \textcolor{cOrange}{$g$} is grip width as a multiple of shoulder joint distance, \textcolor{cRed}{$T_{\text{ecc}}$} is the lowering time in seconds, and \textcolor{cPurple}{$v_{\max}$} is the cap on upward bar speed. The bar path from chest touch ($s = 0$) to lockout ($s = 1$) follows

$$ x(s) = {\color{cBlue}x_t}\,{\color{cTeal}(1 - s)^{1 + J}} $$

where \textcolor{cBlue}{the touch offset $x_t$} anchors the bottom of the lift and \textcolor{cTeal}{the progress factor $(1 - s)^{1 + J}$} pulls the bar back over the shoulders sooner as curvature $J$ increases. Half the extra grip width beyond the shoulders gives the frontal offset $d_z = (g-1)\,\text{SHW}/2$. The arm stops 5 mm short of fully straight so that the elbow angle stays defined, which is why the lockout height is $\sqrt{(L_U + L_F - 0.005)^2 - d_z^2}$.

Torque at a joint is the bar force on that arm times the joint moment arm, so the largest force a joint can hold is its largest torque divided by its moment arm. At each height the static force the lifter can hold is limited by the weakest of three joint actions, because the bar cannot be moved if any single one of these joint actions fails,

$$ F_{\text{static}} = 2\min\left({\color{cBlue}\frac{\tau}{|x|}},\; {\color{cTeal}\frac{k_A\,\tau}{d_z}},\; {\color{cRed}\frac{k_E\,\tau}{d_{\text{elbow}}}}\right) $$

where \textcolor{cBlue}{the side shoulder limit $\tau/|x|$} divides per arm shoulder torque $\tau$ by the horizontal bar offset $|x|$, \textcolor{cTeal}{the front shoulder limit $k_A\tau/d_z$} scales shoulder strength by the frontal ratio $k_A$ over the grip offset $d_z$, and \textcolor{cRed}{the elbow limit $k_E\tau/d_{\text{elbow}}$} scales shoulder strength by the elbow ratio $k_E$ over the elbow moment arm $d_{\text{elbow}}$, doubled for two arms. I solve for $\tau$ so that the textbook technique at full readiness has a 1RM equal to my strength curve today.

As bar speed $v$ rises, available force falls according to the Hill force velocity curve (Hill, 1938),

$$ F = {\color{cBlue}F_{\text{static}}}\,\frac{{\color{cTeal}1 - v/V_0}}{{\color{cOrange}1 + v/(K V_0)}} $$

where \textcolor{cBlue}{the static ceiling $F_{\text{static}}$} is the force available at zero speed, \textcolor{cTeal}{the numerator $1 - v/V_0$} drives force linearly to zero at the unloaded speed ceiling $V_0$, and \textcolor{cOrange}{the curvature denominator $1 + v/(K V_0)$} bends the trade off downward according to the shape parameter $K$. The fitted $K$ is 5.0, the edge of its grid, which keeps the denominator below 1.2 and makes the curve nearly linear. In bench press terms, a light bar moves fast and a heavy bar grinds slowly, and $V_0$ is the top speed of an unloaded bar, where the force the muscle can produce drops to zero. $K$ sets how much the relationship bends, so a large $K$ at the grid edge means a nearly straight trade off between force and speed. I integrate the concentric phase over a grid of heights. A repetition fails if the bar stalls. Each finished repetition drains capacity at the rate implied by the lifter model,

$$ \lambda = \frac{{\color{cBlue}-\ln p}}{{\color{cTeal}r(p)}} $$

plus a time under tension term, where \textcolor{cBlue}{the log capacity gap $-\ln p$} measures how far capacity can drop from full readiness before hitting the minimum needed for relative load $p$, and \textcolor{cTeal}{the expected repetitions $r(p)$} spreads that drop evenly across the repetition count from Section 4. At the reference time under tension, each finished repetition multiplies capacity by $e^{-\lambda}$, so after $r(p)$ repetitions capacity has fallen by $e^{-\lambda r(p)} = p$ to the minimum needed at load $p$. A longer repetition drains more capacity through the multiplier

$$ c_{\text{next}} = c\,\exp\!\left(-{\color{cBlue}\lambda}\left[1 + {\color{cOrange}0.3}\left(\frac{{\color{cTeal}T_{\text{ecc}} + t}}{2.5} - 1\right)\right]\right) $$

where $c$ is capacity before the repetition and $t$ is its concentric time, \textcolor{cBlue}{the base rate $\lambda$} is the fatigue per repetition from the lifter model, \textcolor{cTeal}{the repetition duration $T_{\text{ecc}} + t$} is compared with the reference duration of 2.5 s, and \textcolor{cOrange}{the gain $0.3$} is my assumed extra fatigue per unit of relative extra duration.

![Side view at chest touch, with the moment arms.](figs/moment_arms.png){width=60%}

![Front view at chest touch for three grips.](figs/front_view_grip.png){width=75%}

## 5.2 Reinforcement learning framing

Supervised learning fits a mapping from inputs to known target labels. My earlier workout pipeline used supervised learning to predict repetitions from load and training history, which works when the historical log contains examples of the outcome. It cannot tell me how to change my bench press technique because grip width, lowering tempo and chest touch point never varied across my plain logged sets, so there are no labeled examples of untested techniques to learn from.

Reinforcement learning (RL) handles this setting by learning through trial and error from a scalar reward rather than from labeled examples. In gym terms, the agent is the optimizer choosing how to lift, the environment is the physics simulator paired with the lifter model, an action is one five number technique $u$, an episode is one simulated working set at 215 lb on a randomly drawn daily readiness, the reward $R$ is the single score returned at the end of that set, and the policy is a probability distribution over actions that shifts toward higher reward over repeated trials. This trial and error search counts as RL because after each try the agent receives only a score and never the right answer, so it must infer which techniques are better from the scores alone.

Because the agent picks one technique for the entire set, observes one reward and then the set ends, this main problem is a one step bandit, also called a one step Markov decision process with no state transition and no discount factor. A discount factor $\gamma$ is a number at most one that would weight a reward received $k$ steps later by $\gamma^k$, and it is absent here because each episode has only one reward. One episode runs as follows. The agent picks the textbook technique, the simulator draws that day's readiness, the set is simulated repetition by repetition until the lifter fails, and the episode returns one scalar reward, whose average over readiness is 0.103 for the textbook technique. Section 7.4 later adds a multi step sequential version where the agent observes fatigue state and adjusts tempo repetition by repetition.

## 5.3 Reward

The reward for one set at 215 lb is

$$ R(u) = {\color{cBlue} w_P\,\frac{\bar P}{500}} + {\color{cTeal} w_R\,\frac{n}{10}} - {\color{cRed} w_S\,S} $$

Here \textcolor{cBlue}{the power term} rewards mean concentric power $\bar P$ in watts relative to a 500 W reference, \textcolor{cTeal}{the repetition term} rewards completed repetitions $n$ relative to a 10 repetition reference, and \textcolor{cRed}{the stress penalty} subtracts a stress proxy $S$, defined as the peak share of shoulder torque used plus $0.5(\text{ROM}/T_{\text{ecc}})^2$. The default weights are all one.

I combine power, repetitions and stress because a useful working set should move the bar quickly, sustain several repetitions and avoid extreme joint loading or uncontrolled dropping. Dividing by 500 W and 10 repetitions puts both positive terms near one for a typical 215 lb set (roughly 350 to 400 W and 7 to 10 repetitions), matching the magnitude of $S$ so no single component dominates at unit weights. I keep 1RM out of the reward on purpose so that the set score reflects working set quality while 1RM remains an independent check on whether the learned technique actually raises peak capacity.

On each trial the agent picks $u$, the simulator draws daily readiness $\epsilon$ from a log normal distribution with log standard deviation 0.0666, and the episode returns $R(u,\epsilon)$. The optimization objective is expected reward under the policy,

$$ J(\theta) = {\color{cBlue}\mathbb{E}_{u \sim \pi_\theta,\,\epsilon}}\left[{\color{cRed}R(u,\epsilon)}\right] $$

where \textcolor{cBlue}{the expectation over policy draws $u$ and readiness $\epsilon$} averages across both exploration noise and day to day strength swings, and \textcolor{cRed}{the set reward $R(u,\epsilon)$} scores each simulated set. When reporting final results I average over eight fixed readiness quantiles so that every method is scored on the exact same days.

## 5.4 Inputs

| Input | Value | Source |
|---|---|---|
| strength today | 274.2 lb | my log, strength curve |
| readiness SD | 0.0666 | my log, residuals |
| $a, b, \phi$ | 12.69, 0.407, 0.0112 | my log, robust fit |
| height $H$ | 1.85 m | stated by me |
| upper arm, forearm to middle of hand | $0.186H$, $0.200H$ | Winter (2009), forearm $0.146H$ plus half the hand $0.054H$ |
| shoulder joint distance | 0.395 m | assumed proportion of height, not measured |
| grip of the default technique | 1.6 times shoulder joint distance | my choice of an average grip |
| chest height | 0.332 m | InertiaX median range of motion |
| $V_0$, $K$ | 1.9 m/s, 5.0 (grid edge) | tuned to InertiaX first reps |
| $k_A$ | 2.0 | tuned to Larsen and Wagner, sensitivity in 7.3 |
| $k_E$ | 3.0 | tuned to Larsen and Wagner (grid edge) |
| time under tension term | reference 2.5 s, gain 0.3 | my choice, not fitted |
| stress proxy | as above | my choice, not fitted |
| load | 215 lb | a typical working load in my log |

## 5.5 Calibration

Velocity. I binned the 259 InertiaX first repetitions into six relative load bins and fitted $V_0$ and $K$ on a grid to the bin medians. A grid fit tries every candidate pair of $V_0$ and $K$ on a fixed grid and keeps the pair whose simulated bin medians are closest to the public medians, which works without a gradient of the simulator. Chest height (0.332 m) is not fitted to velocity. It is the lockout height minus the median range of motion in the same data. The fit has a root mean square error of 0.051 m/s. The worst bins are the lightest (0.92 public against 0.99 simulated) and the heaviest (0.33 against 0.27). $K$ landed on the edge of its grid at 5.0. This is a fit, not a test.

Grip. I tuned $k_A$ and $k_E$ so that the narrow and wide grips of Larsen keep close to the medium grip. The best grid point gives narrow over medium of 0.84 and wide over medium of 1.00, with $k_E$ on the edge of its grid at 3.0 and $k_A$ anywhere between 1.75 and 2.1. Given the noise in Larsen, this only rules out settings where a grip is clearly much weaker.

Behavior after tuning. At full readiness the simulator gives 13, 10, 8, 5 and 3 repetitions at 135, 175, 215, 245 and 265 lb, against 12.8, 10.1, 7.5, 5.3 and 3.2 from my repetition curve. Grips of 1.0, 1.4, 1.6, 1.7 and 2.1 give simulated 1RMs of 228.9, 274.2, 274.2, 274.2 and 200.8 lb. These agree with my log by construction, so they show the pieces fit together rather than that the simulator is right. The textbook 1RM is 274.2 lb at full readiness here and 274.7 lb in the leaderboard, because the leaderboard averages over eight readiness quantiles and the mean of those readiness values is slightly above one.

# 6. Class models

## 6.1 Prediction

This comparison is the only place where a model meets real outcomes. It covers bench sets only. I compare the lifter model with the models from my earlier pipeline, using the same features, the same hyperparameter grids and the same session bootstrap. The task is to predict repetitions in a set, scored by mean absolute error (MAE), the average number of repetitions by which a prediction misses the actual set count. Development scores use six rolling origin folds, where each fold trains on earlier sessions and tests on the next block of sessions, and the holdout is the window described in Section 3. The lifter model also sees fatigue from earlier sets, so for fairness I refit every learned class model (linear regression, kNN, decision tree, random forest and gradient boosting) with that fatigue feature added. The refit rows are marked with plus fatigue.

| Model | Dev MAE | Dev diff vs repeat last | Holdout MAE | Holdout diff vs repeat last |
|---|---|---|---|---|
| mean | 2.428 | +0.42 [+0.25, +0.59] | 3.055 | +1.70 [+1.20, +2.07] |
| repeat last set | 2.006 | | 1.357 | |
| inverse Epley | 4.455 | +2.45 [+2.03, +2.89] | 2.926 | +1.57 [+0.86, +2.21] |
| linear regression | 2.253 | +0.25 [−0.00, +0.54] | 1.295 | −0.06 [−0.47, +0.26] |
| kNN | 1.876 | −0.13 [−0.24, −0.01] | 1.142 | −0.21 [−0.67, +0.14] |
| decision tree | 1.953 | −0.05 [−0.18, +0.08] | 0.935 | −0.42 [−0.92, −0.04] |
| random forest | 1.793 | −0.21 [−0.33, −0.10] | 1.095 | −0.26 [−0.71, +0.10] |
| gradient boosting | 1.794 | −0.21 [−0.35, −0.07] | 1.289 | −0.07 [−0.52, +0.29] |
| linear regression + fatigue | 2.388 | +0.38 [+0.06, +0.75] | 1.320 | −0.04 [−0.45, +0.28] |
| kNN + fatigue | 1.909 | −0.10 [−0.22, +0.03] | 1.276 | −0.08 [−0.51, +0.25] |
| decision tree + fatigue | 2.004 | −0.00 [−0.15, +0.15] | 0.935 | −0.42 [−0.92, −0.04] |
| random forest + fatigue | 1.793 | −0.21 [−0.34, −0.09] | 1.105 | −0.25 [−0.70, +0.11] |
| gradient boosting + fatigue | 1.815 | −0.19 [−0.33, −0.05] | 1.318 | −0.04 [−0.48, +0.33] |
| lifter model | 2.244 | +0.24 [+0.04, +0.44] | 1.987 | +0.63 [+0.19, +1.03] |

The lifter model is worse than simply repeating the last set, on development and on holdout. Random forest, gradient boosting and kNN beat that baseline on development, with intervals that exclude zero (kNN only barely). Adding the fatigue feature does not help the class models (random forest 1.793 with and without it, kNN 1.876 to 1.909, linear regression 2.253 to 2.388 on development, and kNN no longer excludes zero), so the gap is not about the lifter model seeing extra information. The three parameter curve is too rigid for my sets. I still use it inside the simulator because it is the only model here with an interpretable intensity and fatigue structure, which the simulator needs, but this table says its repetition predictions should be read loosely.

## 6.2 Class models as optimizers

The class models can also act as optimizers, used here as surrogates, meaning regression models that stand in for the simulator when predicting reward. I spend the 512 call budget on uniformly random techniques, fit a random forest or a kNN regressor to their rewards with the settings from my earlier pipeline, and take the technique with the highest predicted reward among 20000 random candidates. The fit is redone every 64 calls, which gives a learning curve. This surrogate approach is in Table 2.

# 7. RL results

## 7.1 Optimizers

All optimizers search the same box of actions (Table 1) and get 512 simulator calls.

| Action | Low | High | Textbook |
|---|---|---|---|
| touch point $x_t$ (m) | −0.15 | −0.05 | −0.08 |
| curvature $J$ | 0 | 2.0 | 1.0 |
| grip $g$ | 1.0 | 2.2 | 1.6 |
| lowering time $T_{\text{ecc}}$ (s) | 0.4 | 3.0 | 2.0 |
| speed cap $v_{\max}$ (m/s) | 0.2 | 1.5 | 1.5 |

Table 1. Action bounds. The upper bound of the touch point at 0.05 m is imposed by me. The named techniques in the leaderboard are wide $(-0.12, 0.6, 2.1, 1.5, 1.5)$, close $(-0.10, 0.8, 1.1, 2.0, 1.5)$, straight line $(-0.08, 0, 1.6, 2.0, 1.5)$, bounce $(-0.06, 1.0, 1.6, 0.4, 1.5)$ and slow tempo $(-0.08, 1.0, 1.6, 3.0, 0.3)$, in the order of the table.

Policy parameterization. Both RL methods represent a policy as a probability distribution over techniques rather than a single deterministic choice, so the optimizer keeps testing nearby variations while shifting toward better lifts. I rescale every action coordinate to the unit box $[0,1]^5$ and use a diagonal Gaussian policy $\pi_\theta(u) = \mathcal{N}(u;\mu,\operatorname{diag}\sigma^2)$ parameterized by $\theta = (\mu, \log\sigma)$. I optimize $\log\sigma$ rather than $\sigma$ because its exponential is always positive, and equal steps in $\log\sigma$ are equal percentage changes in $\sigma$. Physically, $\mu$ is the current best guess technique and $\sigma$ is the exploration spread around that guess along each of the five dimensions. Keeping actions inside the box can be handled in two ways. Untuned REINFORCE and CEM use box clipping, which truncates any sample outside $[0,1]$ onto the boundary, though for gradient updates clipping creates flat regions at the edges. In those regions every draw past a bound becomes the same boundary technique with the same reward, so the scores of those draws cancel and the gradient near the edge weakens, and in \texttt{rl.py} the score is computed from the unclipped draw while the simulator clips the action. Tuned REINFORCE instead samples $u$ from an unbounded Gaussian and passes it through a logistic squash $1/(1 + e^{-u})$, which maps every draw smoothly into $(0,1)$ without flat clipped tails.

REINFORCE. To raise expected reward $J(\theta)$ by gradient ascent, I would ideally differentiate $R(u)$ directly with respect to $u$. That is not available here because the physics simulator integrates bar motion over a height grid and stops abruptly when a repetition stalls. The log derivative trick (Williams, 1992), also called the score function estimator, avoids differentiating the simulator by rewriting the gradient of the expectation as an expectation of a gradient. The identity behind it is $\nabla_\theta \log \pi_\theta(u) = \nabla_\theta \pi_\theta(u) / \pi_\theta(u)$, which rearranges to $\nabla_\theta \pi_\theta(u) = \pi_\theta(u)\,\nabla_\theta \log \pi_\theta(u)$ and replaces the derivative of the density inside the integral. Since each simulated reward also depends on the drawn readiness $\epsilon$, the expectation below averages over readiness as well as over $u$,

$$ \nabla_\theta J = \nabla_\theta \int \pi_\theta(u) R(u)\,du = \int {\color{cBlue}\pi_\theta(u)\,\nabla_\theta \log \pi_\theta(u)}\,{\color{cRed}R(u)}\,du = \mathbb{E}_{u\sim\pi_\theta}\left[{\color{cBlue}\nabla_\theta \log\pi_\theta(u)}\,{\color{cRed}R(u)}\right] $$

Here \textcolor{cBlue}{the score term $\nabla_\theta \log \pi_\theta(u)$} depends only on the known Gaussian density and never differentiates through the simulator, while \textcolor{cRed}{the simulator reward $R(u)$} acts as a scalar weight on that direction.

Raw reward weights produce noisy gradient estimates because every positive reward pushes the policy toward its sample even when that sample was mediocre. Subtracting a constant baseline $b$ cuts variance without adding bias because the density integrates to one, so $\mathbb{E}_{u\sim\pi_\theta}[\nabla_\theta \log \pi_\theta(u)] = \nabla_\theta \int \pi_\theta(u)\,du = 0$ and subtracting $b\,\nabla_\theta \log \pi_\theta(u)$ has zero expectation. I use the batch mean reward $\bar R$ as the baseline and divide by the batch standard deviation $s_R$ to keep step sizes steady across reward scales, giving the batch gradient estimate

$$ \hat g = \frac{1}{B}\sum_{i=1}^{B} {\color{cBlue}\nabla_\theta \log \pi_\theta(u_i)}\;{\color{cRed}\frac{R_i - \bar R}{s_R}} $$

Here \textcolor{cBlue}{the score vector} points $\mu$ and $\log\sigma$ in the direction that makes action $u_i$ more likely, and \textcolor{cRed}{the standardized advantage} scales that direction by how far $u_i$ outperformed or trailed the batch mean $\bar R$. For the Gaussian policy, the two components of the score are

$$ \nabla_\mu \log \pi_\theta(u_i) = \frac{u_i - \mu}{\sigma^2}, \qquad \nabla_{\log\sigma} \log \pi_\theta(u_i) = \frac{(u_i - \mu)^2}{\sigma^2} - 1 $$

When a technique beats the batch mean, the first term pulls $\mu$ toward $u_i$, while the second term widens $\sigma$ if $u_i$ lay more than one standard deviation from $\mu$ and narrows $\sigma$ if $u_i$ lay close to $\mu$. When $u_i$ trails the batch mean the advantage is negative, so both directions reverse. The learning rate sets the base step size along $\hat g$, and Adam (Kingma and Ba, 2015) adapts that step per parameter using running averages of the gradient and its squared magnitude so updates stay well scaled under noisy batches. Adam divides each parameter step by the running magnitude of that parameter's own gradient, which matters here because the gradients of $\mu$ and $\log\sigma$ have different scales.

Worked example. Take one action dimension with $\mu = 0.5$ and $\sigma = 0.3$, and three draws $u_i = 0.7, 0.5, 0.3$ with rewards $R_i = 0.40, 0.30, 0.20$. The batch mean is $\bar R = 0.30$ and the batch standard deviation is $s_R = 0.082$, so the standardized advantages are $1.225$, $0$ and $-1.225$. The $\mu$ scores $(u_i - \mu)/\sigma^2$ are $2.222$, $0$ and $-2.222$, and the $\log\sigma$ scores $(u_i - \mu)^2/\sigma^2 - 1$ are $-0.556$, $-1$ and $-0.556$, since the outer draws lie $0.667\sigma$ from $\mu$. Averaging advantage times score over the batch gives $\hat g_\mu = 1.814$, which pushes $\mu$ upward, and $\hat g_{\log\sigma} = 0$, because the outer draws pull $\sigma$ in opposite directions that cancel exactly and the middle draw has zero advantage.

Cross entropy method (CEM). CEM (Rubinstein, 1999) is a derivative free evolutionary search that uses only reward ranks. Because only ranks matter, CEM gives the same elites if the reward is rescaled, and a noisy readiness draw changes the result only when it changes the ordering. Each round follows four steps. It samples $N$ candidate techniques from $\mathcal{N}(\mu,\operatorname{diag}\sigma^2)$ clipped to the unit box, evaluates every candidate in the simulator, keeps the top elite fraction $\mathcal{E}$ by rank, and updates the policy mean and spread toward those elites,

$$ \mu \leftarrow {\color{cTeal}(1-\alpha)\,\mu} + {\color{cOrange}\alpha\,\frac{1}{|\mathcal{E}|}\sum_{i\in\mathcal{E}} u_i}, \qquad \sigma \leftarrow {\color{cTeal}(1-\alpha)\,\sigma} + {\color{cOrange}\alpha\,\operatorname{sd}(\mathcal{E})} + {\color{cPurple}0.01} $$

Here \textcolor{cTeal}{the persistence term} retains memory of the previous distribution to smooth out noisy readiness draws, \textcolor{cOrange}{the elite update} pulls the mean and spread toward the top ranked techniques, and \textcolor{cPurple}{the floor $0.01$} prevents the exploration spread from collapsing to zero too early. Without that floor, the elite spread can shrink around a technique that happened to get lucky readiness early, and CEM would stop exploring before finding better techniques. Unlike REINFORCE, which weights every sample in the batch by its numerical advantage, CEM discards non elite samples completely and depends only on which candidates ranked highest. With population 32, the elite set is the top 6 candidates, about 19% of the population. This rank based update is steadier across seeds, with a reward SD of 0.007 for CEM against 0.093 for tuned REINFORCE, which uses the numerical reward magnitudes through its advantages.

![One iteration of the optimizers.](figs/rl_iteration.png){width=90%}

Settings and tuning. The untuned settings were CEM with population 32, elite 6 and $\alpha = 0.7$, and REINFORCE with learning rate 0.05, starting $\sigma$ 0.3 and batch 32. I tuned each on separate seeds (100 to 104) and reported on seeds 0 to 4. The tuning kept CEM at population 32, elite 6 and $\alpha = 0.7$ (tuning mean 0.381), so tuned and untuned CEM are the same method here. For REINFORCE it chose learning rate 0.3, starting $\sigma$ 0.4, batch 16 and a logistic squash of the policy mean (tuning mean 0.306). The grid search uses four levels on four actions and two on the speed cap, 512 points.

## 7.2 Results

| Method | Mean reward | SD | Worst seed | Reps | 1RM (lb) |
|---|---|---|---|---|---|
| CEM (untuned and tuned are the same settings) | 0.371 | 0.007 | 0.365 | 6.92 | 260.0 |
| REINFORCE tuned | 0.330 | 0.093 | 0.181 | 6.35 | 258.7 |
| grid search | 0.326 | 0.033 | 0.284 | 7.12 | 271.9 |
| surrogate random forest | 0.323 | 0.050 | 0.253 | 6.28 | 256.9 |
| surrogate kNN | 0.269 | 0.107 | 0.080 | 5.38 | 245.1 |
| random search | 0.227 | 0.065 | 0.140 | 5.70 | 245.2 |
| REINFORCE untuned | 0.029 | 0.102 | −0.084 | 2.45 | 210.6 |
| CEM, 2048 calls | 0.387 | 0.020 | 0.354 | 6.83 | 257.1 |
| REINFORCE tuned, 2048 calls | 0.184 | 0.109 | 0.000 | 2.98 | 221.9 |

Table 2. Expected reward of each method's final technique, five seeds. The textbook technique scores 0.103.

CEM is the most reliable optimizer at this budget (0.371, SD 0.007, worst seed 0.365), and tuning left it unchanged. Tuning helped REINFORCE a great deal (0.029 to 0.330) but it stays unstable across seeds (SD 0.093, worst seed 0.181). With 2048 calls CEM reaches 0.387 (SD 0.020), while tuned REINFORCE ends at 0.184 (SD 0.109, one seed at 0.000). Its mean curve rises to 0.353 at 768 calls, then falls from 0.322 at 1344 calls to 0.006 at 1664 calls and recovers only partly, so more budget did not help it. I did not investigate the cause. Budget order matters too. At 64 calls random search (0.294) and the kNN surrogate (0.297) lead, grid search is at 0.254 and CEM is at 0.215, because the adaptive methods spend their first calls exploring. The random forest surrogate (0.323) matches grid search (0.326), and the kNN surrogate (0.269) does not.

![Learning curves at 512 calls.](figs/learning_curves.png){width=48%} ![Tuned CEM and REINFORCE with 2048 calls.](figs/learning_curves_long.png){width=48%}

The leaderboard scores the average of the five final techniques from a method, which is a single technique, so its numbers differ slightly from Table 2, which averages the scores of five separate techniques. The CEM seed mean technique touches at $-0.058$ m, uses a grip of 1.34 and lowers in 1.31 s with a speed cap of 1.09 m/s.

| Technique | Reward | Power term | Reps term | Stress term | Reps | Power (W) | 1RM (lb) |
|---|---|---|---|---|---|---|---|
| CEM seed mean | 0.383 | 0.590 | 0.700 | −0.907 | 7.0 | 295 | 259.8 |
| REINFORCE seed mean | 0.375 | 0.605 | 0.625 | −0.854 | 6.2 | 302 | 257.9 |
| textbook | 0.103 | 0.771 | 0.750 | −1.418 | 7.5 | 386 | 274.7 |
| straight line | 0.082 | 0.750 | 0.750 | −1.418 | 7.5 | 375 | 274.7 |
| bounce | 0.033 | 0.681 | 1.075 | −1.724 | 10.8 | 341 | 311.1 |
| wide | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 0 | 183.2 |
| close | −0.024 | 0.361 | 0.250 | −0.635 | 2.5 | 181 | 219.8 |
| slow tempo | −0.243 | 0.503 | 0.662 | −1.409 | 6.6 | 251 | 274.7 |

![Technique leaderboard (left) and reward terms for textbook and CEM (right).](figs/leaderboard.png){width=48%} ![](figs/reward_parts.png){width=48%}

The reward terms make the headline clear. Against textbook, the CEM technique loses 0.181 on power, loses 0.050 on reps and gains 0.511 on stress. The stress term counts shoulder torque plus the fast lowering penalty, with nothing for the elbow, and the animation shows why the agent wins it. On the first repetition at full readiness the CEM technique lowers the peak shoulder torque from 84.5 to 49.5 N m while raising the peak elbow torque from 119.8 to 142.0 N m, and nothing in the reward charges for the elbow. The bounce technique shows the same weakness from the other side. Its 311 lb 1RM comes from its touch point of 0.06 m instead of 0.08 m, which shortens the moment arm at no cost. Its fast lowering time has no effect on 1RM in the simulator. I checked this by changing only the touch point of the textbook technique to 0.06 m, which gives 310.5 lb at full readiness, and by changing only its lowering time to 0.4 s, which leaves 274.2 lb unchanged.

## 7.3 Sensitivity

Reward weights. I reran CEM with seven weight settings.

| Weights $(w_P, w_R, w_S)$ | Reward | Textbook reward | Reps | Power (W) | 1RM (lb) | Grip | Lowering (s) |
|---|---|---|---|---|---|---|---|
| (1, 1, 0) | 1.739 | 1.521 | 10.5 | 344 | 310.7 | 1.58 | 0.58 |
| (1, 1, 0.25) | 1.334 | 1.167 | 9.8 | 344 | 303.4 | 1.55 | 0.86 |
| (1, 1, 0.5) | 0.975 | 0.812 | 9.1 | 339 | 292.2 | 1.50 | 1.03 |
| (1, 1, 1) | 0.371 | 0.103 | 6.9 | 294 | 260.0 | 1.34 | 1.31 |
| (1, 1, 2) | 0.000 | −1.315 | 0.0 | 0 | 172.6 | 1.73 | 1.66 |
| (2, 1, 1) | 1.027 | 0.874 | 8.1 | 328 | 279.1 | 1.44 | 1.35 |
| (1, 2, 1) | 1.260 | 0.853 | 9.0 | 338 | 290.3 | 1.50 | 0.96 |

The table tracks the trade off built into the three reward terms. As the stress weight $w_S$ drops from 1 to 0, the brake on shoulder torque and drop speed disappears, so the agent widens its grip back toward 1.58, lowers faster (0.58 s) and exploits the free moment arm at a 0.068 m touch point to reach 10.5 repetitions and a 311 lb 1RM. Doubling the power weight $w_P$ raises bar power from 294 to 328 W by widening grip and lifting faster, while doubling the repetition weight $w_R$ pushes the agent toward shorter lowering times (0.96 s) to preserve capacity for 9.0 repetitions. Even with double power weight, no setting beats textbook on power (386 W). With double stress weight ($w_S = 2$), the best action is to fail the first repetition and score zero, since any completed set costs more stress than it earns.

Shoulder and elbow ratios. The close grip ratio of 0.774 can be matched by two elbow ratios, a low root near 0.4 and a high root between 1.4 and 2.7, so I ran a sensitivity sweep, rerunning the optimizer while varying one assumption at a time, with $k_A$ from 0.8 to 2.4 at both roots, once for the close grip target of 0.774 and once for a higher target of 0.952. At the low root the elbow limits every grip, the learned grip rises to between 2.0 and 2.2 and the learned 1RM is 476 to 656 lb, which is absurd. At the high root with the 0.774 target the learned grip stays between 1.46 and 1.61 and the learned 1RM between 185 and 265 lb. At the high root with the 0.952 target the learned grip is between 1.32 and 1.53 and the learned 1RM between 238 and 290 lb (238 to 276 lb from $k_A = 1.2$ upward, and 290 and 280 lb at $k_A = 0.8$ and 1.0). I call a row plausible if three checks hold. The learned 1RM is within 10% of my strength, the 1.7 grip 1RM is within 10% of the textbook 1RM, and the close grip ratio reached is within 0.02 of its target. No row passes all three. The closest is the 0.774 target at $k_A = 2.4$, where the learned 1RM of 245.7 lb sits just under the lower limit of 246.8 lb. The 0.952 target is reached only at $k_A \le 1.2$, where the 1.7 grip drops to 235 lb and fails the second check. The headline setting ($k_A = 2.0$, $k_E = 3.0$) is not a row of this sweep, because the sweep solves for $k_E$ at each row. The two rows at $k_A = 2.0$ give a grip of 1.48 to 1.53 and a learned 1RM of 185 to 238 lb, against 1.34 and 260.0 lb for the headline setting. So the exact grip and 1RM numbers are fragile and depend on two strength ratios I never measured. The answer of no holds anyway. No high root row reaches 294 lb, which is twenty pounds above my current 274 lb, since the largest is 290 lb.

![Sensitivity of the learned grip and 1RM to the shoulder strength ratio. The band is 10% around my current 1RM.](figs/sensitivity.png){width=95%}

![Reps and 1RM of the CEM technique under seven reward weightings.](figs/weights.png){width=95%}

## 7.4 Sequential RL

To give RL a real state, I made each repetition a step. Unlike the one step bandit of Section 5.2, this is a multi step Markov decision process, because the state changes after each repetition and each tempo choice changes the capacity left for later repetitions. Path and grip stay at the textbook values. The state vector is $s_t = (1,\; n_t/10,\; \log(\text{capacity} / \text{capacity needed}))$, where $n_t$ is the number of repetitions completed before repetition $t$ starts and so begins at 0. The three entries are a bias term, the completed repetitions and the remaining strength margin. After repetition $t$ finishes, the transition increments the repetition count by one and lowers remaining capacity according to the fatigue decay and time under tension from Section 5.1. The episode ends when capacity falls below the minimum needed for 215 lb or a repetition stalls.

At each step the agent chooses that repetition's lowering time and speed cap from a linear logistic policy,

$$ z_t \sim \mathcal{N}\!\left({\color{cBlue}W s_t},\; \operatorname{diag}\sigma^2\right), \qquad u_t = \text{LO} + \frac{\text{HI} - \text{LO}}{{\color{cTeal}1 + e^{-z_t}}} $$

where \textcolor{cBlue}{the linear predictor $W s_t$} maps the three state features into two action logits, unbounded raw scores that the logistic function maps inside the bounds, and \textcolor{cTeal}{the logistic denominator $1 + e^{-z_t}$} squashes those unbounded draws smoothly between the lower and upper tempo bounds $\text{LO}$ and $\text{HI}$. Here $W$ is a $2 \times 3$ matrix, with one row for lowering time and one for the speed cap, and its three columns weight the bias, the completed repetitions and the strength margin, which lets the chosen tempo shift as the set goes on. The reward for repetition $t$ is

$$ r_t = {\color{cBlue}\frac{P_t}{5000}} + {\color{cTeal}0.1} - {\color{cRed}\frac{S_t}{10}} $$

where \textcolor{cBlue}{the power credit} scores concentric bar power on repetition $t$, \textcolor{cTeal}{the completion bonus} adds a fixed 0.1 for every finished repetition, and \textcolor{cRed}{the stress cost} subtracts that repetition's stress proxy. Because a tempo choice on repetition $t$ can influence repetition $t$ and later repetitions (through remaining capacity) but can never alter earlier repetitions, credit assignment scores each step by its return to go $G_t = \sum_{k=t}^{T-1} r_k$ rather than the total set return. For example, a fast lowering on repetition 1 saves capacity that helps later repetitions, while the full set return would also credit the tempo chosen on a later repetition $t$ for rewards earned before repetition $t$, which that choice could not influence, and $G_t$ drops those earlier rewards. Averaging over all $M$ steps in a batch of 16 sets gives the gradient update

$$ \hat g = \frac{1}{M}\sum {\color{cBlue}\nabla_\theta \log \pi_\theta(z_t \mid s_t)}\;{\color{cRed}\frac{G_t - b_t}{s_G}} $$

where \textcolor{cBlue}{the per step score} adjusts the weight matrix $W$ and $\log\sigma$ toward $z_t$ at state $s_t$, and \textcolor{cRed}{the return to go advantage} compares $G_t$ against the per step batch mean baseline $b_t$ scaled by the batch advantage standard deviation $s_G$. Here $b_t$ is the average return to go from step $t$ over the sets in the batch that reached step $t$.

This is a different objective from the set reward in Section 5.3, which averages power and stress over the set. The per repetition version scales power and stress by the number of repetitions, and the fixed +0.1 per finished repetition encourages more repetitions, so the textbook tempo scores 0.271 here and 0.103 in Table 2, and the two numbers cannot be compared. The capacity in the state lives inside the simulator, and a real lifter cannot observe it, so this policy shows what a state would be worth and not something I could follow in the gym. I compared this sequential REINFORCE policy with CEM over one fixed tempo for the whole set. The sequential policy reaches 0.270 (SD 0.000), the best fixed tempo 0.273 (SD 0.001) and the textbook tempo 0.271. The learned policy barely moves from its start, with a lowering time of 1.980 s on the first repetition and 1.992 s on the eighth, so it stays near the textbook 2.0 s for every repetition. This is plausible with only 32 updates, since each update moves $W$ only slightly. This null result is limited, because the 512 set budget gives only 32 updates at a learning rate of 0.01 starting from the textbook tempo. It is consistent with a changing tempo having little to offer in this simulator, but I did not test that explanation.

![Final return of each approach on a full axis (left) and the learned per repetition policy (right).](figs/sequential.png){width=95%}

# 8. Discussion

The optimizer acts as an adversarial tester of the simulator. Each large gain it found, the free moment arm from the touch point, the shift of load from the shoulder to the elbow and the zero reward from lifting nothing under a heavy stress weight, sat exactly where my model charged nothing or too much for something a real lifter would handle differently.

The simulator has no stretch reflex, no leg drive, no arch and no bar whip, and it treats both arms as identical. The stress proxy is my own choice, and it decides the headline result. Two strength ratios I never measured decide the grip, and I did not measure my shoulder joint distance. The velocity curve is fitted to points whose relative load the dataset itself estimated from velocity. The holdout was already opened in my earlier pipeline. The lifter model loses to a naive baseline on real sets. None of the simulated technique effects were checked against real lifts, so the leaderboard is a statement about the model, not about me.

# 9. Next steps

The cheapest real test is to film a few sets at 215 lb with the textbook path and with the CEM path and measure bar speed. Measuring my shoulder joint distance and one close grip and wide grip single would pin down the two strength ratios. A stress term built from injury data instead of my guess would make the reward worth optimizing.

# AI statement

I used AI tools to help with formatting, PDF export and wording. The data, analysis choices and results are my own.

# References

```{=latex}
\begingroup\raggedright\urlstyle{same}\hyphenpenalty=10000\exhyphenpenalty=10000\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\everypar{\hangindent=0.5in \hangafter=1}
```

Epley, B. (1985). Poundage chart. In *Boyd Epley workout*. Body Enterprises.

Hill, A. V. (1938). The heat of shortening and the dynamic constants of muscle. *Proceedings of the Royal Society of London, Series B: Biological Sciences*, *126*(843), 136–195. https://doi.org/10.1098/rspb.1938.0050

InertiaX. (2026). *Open VBT dataset* (Version December 12, 2026) [Data set]. CC BY 4.0. <https://sistema.inertiax.pro/datos-abiertos>

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6980

Larsen, S., Gomo, O., & van den Tillaar, R. (2021). A biomechanical analysis of wide, medium, and narrow grip width effects on kinematics, horizontal kinetics, and muscle activity on the sticking region in recreationally trained males during 1RM bench pressing. *Frontiers in Sports and Active Living*, *2*, Article 637066. https://doi.org/10.3389/fspor.2020.637066

Rubinstein, R. Y. (1999). The cross-entropy method for combinatorial and continuous optimization. *Methodology and Computing in Applied Probability*, *1*(2), 127–190. https://doi.org/10.1023/A:1010091220143

Wagner, L. L., Evans, S. A., Weir, J. P., Housh, T. J., & Johnson, G. O. (1992). The effect of grip width on bench press performance. *International Journal of Sport Biomechanics*, *8*(1), 1–10. https://doi.org/10.1123/ijsb.8.1.1

Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, *8*(3–4), 229–256. https://doi.org/10.1007/BF00992696

Winter, D. A. (2009). *Biomechanics and motor control of human movement* (4th ed.). Wiley. https://doi.org/10.1002/9780470549148

```{=latex}
\par\endgroup
```

# Appendix A. Code

Code is available at https://github.com/Almasx/cs156/tree/main/third-assignment.

# Appendix B. Sources for every number

| Section | Numbers | Script | Output |
|---|---|---|---|
| 1 | lifter figure, animation and torques | clean_lift.py (uses human_lift.py) | logs/clean_lift.txt, figs/stick_touch.png, figs/stick_lift.mp4, figs/stick_lift.gif |
| 3 | set and session counts | prep.py | logs/prep.txt |
| 3 | InertiaX counts | public_counts.py | logs/public_counts.txt |
| 3 | close grip ratio | close_grip_ratio.py | logs/close_grip_ratio.txt |
| 4 | strength curve, $a, b, \phi$ | lifter.py | logs/lifter.txt, results/lifter_params.json |
| 5.5 | velocity fit, Spearman | sim_calibrate.py | logs/sim_calibrate.txt, results/sim_calib.json |
| 5.5 | grip tuning | joint_grip_search.py | logs/joint_grip_search.txt |
| 5.5 | reps and grip checks | sim_checks.py, grip_probe.py | logs/sim_checks.txt, logs/grip_probe.txt |
| 6.1 | prediction table | compare.py | logs/compare.txt, results/class_vs_lifter.csv |
| 7.1, 7.2 | tuning, Table 2, curves | tune.py | logs/tune.txt, results/rl_final.csv, results/rl_curves.csv |
| 7.2 | touch point and lowering time check | touch_check.py | logs/sim_checks.txt |
| 7.2 | leaderboard | figs.py | logs/figs.txt, results/leaderboard.csv |
| 7.3 | weights | weights.py | logs/weights.txt, results/weights.csv |
| 7.3 | ratio sweep | sweep.py | logs/sweep.txt, results/sweep.csv |
| 7.4 | sequential RL | seq_rl.py | logs/seq_rl.txt, results/seq_curves.csv |
