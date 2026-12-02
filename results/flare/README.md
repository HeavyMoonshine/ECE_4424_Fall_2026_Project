# Realistic Stellar Flare Experiment

### How do we represent stellar flares?

In the light curve below, we can see that a stellar flare is injected before the target exoplanet activity. These stellar flares have rapid spikes, and slower declines to simulate more realistic noise that the model might encounter.

![Graph showing a stellar flare injected into the light curve](plots/flare_example.png)


### Results

The graphs below show us the results of running the baseline CNN and conformal prediction models on the clean light curves versus light curves with stellar flares. 

![Results of baseline CNN clean/flare and conformal prediction clean/flare results](plots/baseline_vs_conformal_flare.png)

### Takeaways

We can draw 2 major conclusions from these results:

1. As our conformal prediction model's alpha value decreases and becomes more strict, its classification accuracy increases, and false positive rate decreases. However, its abstention rate also increases. The model becomes more accurate, but less confident, and requires more human handoff. This happens because of the conformal prediction model's ability to abstain, which allows it to not make any predictions on light curves it's unsure of, and predict correctly at a higher rate for the curves it does decide to classify.
2. The clean/flare baseline CNN results were identical, and the clean/flare conformal prediction results were nearly identical. This indicates that the improvement in model accuracy really was due to the switch from CNN to conformal prediction, and not simply the nature of the new data.