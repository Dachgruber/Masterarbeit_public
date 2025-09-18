import matplotlib.pyplot as plt
import pandas as pd
import model_test
import models
import utils


PATH = 'Masterarbeit/data/student_kes.csv'

prepper = utils.DataPrepper(PATH)
pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
lenOfDataset = len(pdf.columns)
mdl1 = models.newJaccardModel(lenOfDataset, blendingRatio = 0.5)
mdl1.prep()

mdl2 = model_test.diceThrow(lenOfDataset)
mdl3 = model_test.identityModel(lenOfDataset)

# Define your parameter search space
buckets = ["cold", "mid", "long", "complete"]
methods = ["abs", "exp", "gauss", "mse", "sigmoid"]

fig, axes = plt.subplots(len(buckets), len(methods), figsize=(20, 12), sharex=True, sharey=True)
axes = axes.flatten()

# Loop through parameter combos
for idx, (bucket, method) in enumerate([(b, m) for b in buckets for m in methods]):
    ax = axes[idx]

    # Create a new simulation with the current params
    sim = model_test.TestSimulation(pdf, bucket=bucket, method=method, sigma=1.0)

    # Evaluate the 3 models
    model_names, results_every_model = sim.evaluateModel([
        ('Jaccard 0.5', mdl1),
        ('Dice Throw', mdl2),
        ('Identity', mdl3),
    ], numOfTestStudents=2)

    # Plot each model’s results
    for i, res in enumerate(results_every_model):
        series = pd.Series(res)
        smoothed = series.rolling(window=5, min_periods=1).mean()
        cumulative = series.expanding().mean()
        ax.plot(cumulative, label=model_names[i] if idx == 0 else None)  # legend only once

    ax.set_title(f"bucket={bucket}, method={method}")
    ax.grid(True)

# Global labels
fig.text(0.5, 0.04, 'Anzahl der bearbeiteten Aufgaben', ha='center')
fig.text(0.04, 0.5, 'Genauigkeit der Vorhersage', va='center', rotation='vertical')

# Single legend outside plot
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
