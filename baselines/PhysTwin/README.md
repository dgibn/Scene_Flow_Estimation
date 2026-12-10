# PhysTwin baseline

PhysTwin fits a spring-mass model to one recording and simulates it. It is not a
scene flow method, so these two scripts adapt it to Deform360 and score it with the
project's metrics (`eval_flow.FlowAccumulator`). PhysTwin itself is not vendored here:
run its `optimize_cma.py` / `train_warp.py` / `inference_warp.py` from a PhysTwin checkout.

| file | what it does |
|---|---|
| `d360_to_phystwin.py` | turns one Deform360 episode into a PhysTwin case (`final_data.pkl`, `calibrate.pkl`, `split.json`, `d360_source.json`, ...) |
| `eval_phystwin.py` | turns PhysTwin's simulated vertices into scene flow on Deform360's tracked points and scores it; `--sanity` must give EPE 0 |

Run both from the repo root (or anywhere: `eval_phystwin.py` finds `eval_flow.py` itself):

    python baselines/PhysTwin/d360_to_phystwin.py --episode <processed>/043-dog/episode_0 \
        --case d360_dog_ep0 --out <PhysTwin checkout>/data/different_types
    python baselines/PhysTwin/eval_phystwin.py --root <processed> --episode 043-dog/episode_0 --sanity
    python baselines/PhysTwin/eval_phystwin.py --root <processed> --episode 043-dog/episode_0 \
        --pred <vertices>.npy --source <case>/d360_source.json

Results are written to the repo's `results/phystwin_<class>_<episode>[_byid].json`
(dog and pipe-cleaner, episode 0, are there already).
