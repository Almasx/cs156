# Bench press technique search with reinforcement learning

This project asks whether a reinforcement learning agent can find a better bench press technique than the textbook form. I built a lifter model from my own bench press log, put it inside a two dimensional bench press simulator, and let several optimizers search over five technique settings: chest touch point, bar path curvature, grip width, lowering time and a cap on pressing speed. The optimizers are the cross entropy method (CEM), REINFORCE, grid search, random search, and two surrogate models (random forest and kNN). The paper reports the results and compares the lifter model with class models on real held out sets.

## Folder layout

| Path | Contents |
|---|---|
| data/sets_clean.csv | cleaned workout log used as input |
| public/inertiax/ | InertiaX Open VBT dataset (CC BY 4.0), used to tune bar velocity |
| results/ | tables and fitted parameters written by the scripts |
| figs/ | figures, the chest touch still and the animation (mp4 and gif) |
| logs/ | printed output of each script |
| paper.md, paper.pdf | the report |
| MANIFEST.txt | list of shipped files and the run order |

## Setup

The scripts were run with Python 3.13. Install the Python packages with

    pip install -r requirements.txt

clean_lift.py also needs google-chrome (headless) to turn SVG frames into PNG files, and ffmpeg to encode the mp4 and gif.

## Reproducing the results

Run every command from this folder, because the scripts use relative paths. Send each script's printed output to its log file.

    python3 prep.py > logs/prep.txt
    python3 lifter.py > logs/lifter.txt
    python3 close_grip_ratio.py > logs/close_grip_ratio.txt
    python3 public_counts.py > logs/public_counts.txt
    python3 sim_calibrate.py > logs/sim_calibrate.txt
    python3 joint_grip_search.py > logs/joint_grip_search.txt
    python3 sim_checks.py > logs/sim_checks.txt
    python3 touch_check.py >> logs/sim_checks.txt
    python3 grip_probe.py > logs/grip_probe.txt
    python3 compare.py > logs/compare.txt
    python3 tune.py > logs/tune.txt
    python3 weights.py > logs/weights.txt
    python3 seq_rl.py > logs/seq_rl.txt
    python3 sweep.py > logs/sweep.txt
    python3 sim_calibrate.py > logs/sim_calibrate.txt
    python3 figs.py > logs/figs.txt
    python3 clean_lift.py > logs/clean_lift.txt

What each step does:

1. prep.py filters the flat bench sets and variants from the log into results/bench_sets.csv and results/bench_flat_with_variants.csv.
2. lifter.py fits the strength curve and the repetitions and fatigue curve, and writes results/lifter_params.json, figs/strength_curve.png and figs/reps_curve.png.
3. close_grip_ratio.py and public_counts.py print the close grip ratio and the public dataset counts.
4. sim_calibrate.py tunes the simulator velocity curve and writes results/sim_calib.json. joint_grip_search.py, sim_checks.py, touch_check.py and grip_probe.py check grip and repetition behavior.
5. compare.py compares the lifter model with the class models and writes results/class_vs_lifter.csv.
6. tune.py tunes CEM and REINFORCE and runs every optimizer, writing results/rl_final.csv and results/rl_curves.csv. weights.py and sweep.py run the reward weight and strength ratio checks. seq_rl.py runs the sequential version.
7. sim_calibrate.py runs again after the searches, then figs.py draws the remaining figures and the leaderboard.
8. clean_lift.py draws the lifter at chest touch (figs/stick_touch.png and figs/stick_touch.svg) and the animation (figs/stick_lift.mp4 and figs/stick_lift.gif).

human_lift.py holds the kinematics that clean_lift.py uses. Running it on its own draws the earlier filled body figure.

tune.py, seq_rl.py and sweep.py take the longest, because they run the simulator many times.

## Rebuilding the paper

    pandoc paper.md -s -o paper.tex
    tectonic paper.tex

This needs pandoc and tectonic installed.
