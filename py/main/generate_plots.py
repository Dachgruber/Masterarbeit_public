import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import model_test
import models
import utils
import random

def generateBucketMethodMatrix():
    PATH = 'Masterarbeit/data/student_kes.csv'

    prepper = utils.DataPrepper(PATH)
    pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
    lenOfDataset = len(pdf.columns)
    mdl1 = models.newJaccardModel(lenOfDataset, blendingRatio = 1)
    mdl1.prep()

    mdl2 = models.newJaccardModel(lenOfDataset, blendingRatio = 0)
    mdl2.prep()

    mdl3 = models.newJaccardModel(lenOfDataset, blendingRatio = 0.5)
    mdl3.prep()

    # mdl2 = model_test.diceThrow(lenOfDataset)
    # mdl3 = model_test.identityModel(lenOfDataset)
    # mdl4 = model_test.coinFlip(lenOfDataset)

    # Define the parameter search space
    buckets = ["cold", "mid", "long"]
    # buckets = ["long"]
    methods = [ "linear", "exp",  "mse", "gauss", "sigmoid", "acc" ]
    methodArgs = {
        "exp": {"scale": 0.25},
        "linear": {"max_diff": 1},
        "gauss": {"sigma": 0.33},
        "norm_mae": {"scale": 1.0},
        "sigmoid": {"k": 10.0}
    }

    fig, axes = plt.subplots(len(buckets), len(methods), figsize=(20, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    # Loop through parameter combos
    for idx, (bucket, method) in enumerate([(b, m) for b in buckets for m in methods]):
        ax = axes[idx]

        # Create a new simulation with the current params
        sim = model_test.TestSimulation(pdf, bucket=bucket, method=method, methodArgs=methodArgs.get(method, {}))

        # Evaluate the 3 models
        model_names, results_every_model = sim.evaluateModel([
            ('einfaches Jaccard Modell', mdl1),
            ('erweitertes Jaccard Modell', mdl2),
            ('kombiniertes Modell', mdl3)
        ], numOfTestStudents=10)

        # Plot each model’s results
        for i, res in enumerate(results_every_model):
            series = pd.Series(res)
            smoothed = series.rolling(window=5, min_periods=1).mean()
            cumulative = series.expanding().mean()
            ax.plot(smoothed, label=model_names[i] if idx == 0 else None)  # legend only once

        ax.set_title(f"bucket={bucket} , method={method}")
        ax.grid(True)

    # Global labels
    fig.text(0.5, 0.04, 'Anzahl der bearbeiteten Aufgaben', ha='center')
    fig.text(0.04, 0.5, 'Genauigkeit der Vorhersage', va='center', rotation='vertical')

    # Single legend outside plot
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def generateErrorFunctionPlot():
    methods = [ "exp", "linear", "gauss",  "mse", "acc", "sigmoid"]
    methodArgs = {
        "exp": {"scale": 0.25},
        "linear": {"max_diff": 1},
        "gauss": {"sigma": 0.33},
        "norm_mae": {"scale": 1.0},
        "sigmoid": {"k": 10.0}
    }

    # Example truth value (only the difference matters, but we need a reference)
    truth = 0.0
    d = np.linspace(0, 1, 500)    # differences from 0 to 5

    plt.figure(figsize=(10,6))

    for m in methods:
        # create new simulation for each method
        sim = model_test.TestSimulation(method=m, methodArgs=methodArgs.get(m, {}))
        
        # compute errorFunction values by varying pred
        values = [sim.errorFunction(truth, pred) for pred in d]
        plt.plot(d, values, label=m)

    plt.axhline(0, color="gray", linestyle="--", linewidth=0.7)
    plt.xlabel("Unterschied d = |truth - pred|")
    plt.ylabel("Score")
    plt.title("Vergleich unterschiedlicher Fehlerfunktionen")
    plt.legend()
    plt.grid(True)
    plt.show()

def generateOnePlot():
    PATH = 'Masterarbeit/data/student_kes.csv'

    prepper = utils.DataPrepper(PATH)
    pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
    lenOfDataset = len(pdf.columns)

    mdl1 = models.newJaccardModel(lenOfDataset, blendingRatio = 1)
    mdl1.prep()

    mdl2 = models.newJaccardModel(lenOfDataset, blendingRatio = 0)
    mdl2.prep()

    mdl3 = models.newJaccardModel(lenOfDataset, blendingRatio = 0.5)
    mdl3.prep()


    bucket = "all"
    method = "mse"
    methodArgs = { # these values are determined by eye to get some example shaped curves
        "exp": {"scale": 0.25},
        "linear": {"max_diff": 1},
        "gauss": {"sigma": 0.33},
        "norm_mae": {"scale": 1.0}
    }

    # Create a new simulation with the current params
    sim = model_test.TestSimulation(pdf, bucket=bucket, method=method, methodArgs=methodArgs.get(method, {}))

    # Evaluate the 3 models
    model_names, results_every_model = sim.evaluateModel([
        ('erweitertes Jaccard Modell', mdl2),
        ('kombiniertes Modell', mdl3),
        ('einfaches Jaccard Modell', mdl1)
    ], numOfTestStudents=10)

    plt.figure(figsize=(10,6))

    for i, res in enumerate(results_every_model):
        series = pd.Series(res)
        smoothed = series.rolling(window=10, min_periods=1).mean()
        cumulative = series.expanding().mean()
        plt.plot(cumulative, label=model_names[i]) 

    # loads the mapping df generated by the dataprepper and plots the percentages
    mapping_df = pd.read_csv("task_mapping.csv")
    mapping_df = mapping_df.sort_values("new_task_id")

    # plt.plot(
    #     mapping_df["new_task_id"],
    #     mapping_df["percentage"],
    #     label="Anteil bearbeiteter Aufgaben",
    #     linestyle="--",
    #     color="black"
    # )

    plt.title(f"geglätteter Vergleich der unterschiedlichen Modellvarianten (CA)")    

    # Global labels
    plt.xlabel('Anzahl der bearbeiteten Aufgaben')
    plt.ylabel('Genauigkeit der Vorhersage')

    # Single legend outside plot
    plt.legend(loc="upper center", ncol=3)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def generateSolvingCurve():

    plt.figure(figsize=(10,6))    
    # loads the mapping df generated by the dataprepper and plots the percentages
    mapping_df = pd.read_csv("task_mapping.csv")
    mapping_df = mapping_df.sort_values("new_task_id")

    plt.plot(
        mapping_df["new_task_id"],
        mapping_df["num_sids"],
        label="Anteil bearbeiteter Aufgaben",
        linestyle="--",
        color="black"
    )

    plt.title(f"Bearbeitungsquote der vorliegenden Aufgaben")    

    # Global labels
    plt.xlabel('Aufgabenindex')

    # Single legend outside plot
    plt.legend(loc="upper center", ncol=3)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def generateAUCs():
    PATH = 'Masterarbeit/data/student_kes.csv'

    prepper = utils.DataPrepper(PATH)
    pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
    lenOfDataset = len(pdf.columns)

    mdl1 = models.newJaccardModel(lenOfDataset, blendingRatio = 1)
    mdl1.prep()

    mdl2 = models.newJaccardModel(lenOfDataset, blendingRatio = 0)
    mdl2.prep()

    mdl3 = models.newJaccardModel(lenOfDataset, blendingRatio = 0.5)
    mdl3.prep()


    bucket = "all"
    method = "mse"
    methodArgs = { # these values are determined by eye to get some example shaped curves
        "exp": {"scale": 0.25},
        "linear": {"max_diff": 1},
        "gauss": {"sigma": 0.33},
        "norm_mae": {"scale": 1.0}
    }

    # Create a new simulation with the current params
    sim = model_test.TestSimulation(pdf, bucket=bucket, method=method, methodArgs=methodArgs.get(method, {}))

    # Evaluate the 3 models
    results = sim.evaluateModelAUC([
        ('erweitertes Jaccard Modell', mdl2),
        ('kombiniertes Modell', mdl3),
        ('einfaches Jaccard Modell', mdl1)
    ], numOfTestStudents=10)

generateAUCs()
# generateErrorFunctionPlot()
# generateBucketMethodMatrix()

# generateOnePlot()
# generateSolvingCurve()