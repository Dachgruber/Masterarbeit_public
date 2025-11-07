import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import numpy as np
import model_test
import models
import utils
import random
import ast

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
    # buckets = ["cold", "mid", "long", "complete"]
    buckets = ["cold", "mid", "long"]
    # buckets = ["long"]
    # methods = [ "linear", "exp",  "mse", "gauss", "sigmoid", "acc" ]
    # methods = ["mse"]
    methods = [ "mse", "exp",  "gauss" ]
    methodArgs = {
        "exp": {"scale": 0.25},
        "linear": {"max_diff": 1},
        "gauss": {"sigma": 0.33},
        "norm_mae": {"scale": 1.0},
        "sigmoid": {"k": 10.0}
    }

    fig, axes = plt.subplots(len(buckets), len(methods), figsize=(8, 5), sharex=True, sharey=True)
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
    d = np.linspace(0, 1, 500)    # differences from 0 to 1 in smol steps

    plt.figure(figsize=(10,6))

    for m in methods:
        # create new simulation for each method
        sim = model_test.TestSimulation(method=m, methodArgs=methodArgs.get(m, {}))
        
        # compute errorFunction values by varying pred
        values = [sim.errorFunction(truth, pred) for pred in d]
        plt.plot(d, values, label=m)

    plt.axhline(0, color="gray", linestyle="--", linewidth=0.7)
    plt.xlabel("Unterschied $\it{d}$ = |truth - pred|")
    plt.ylabel("Score $\it{S}$")
    plt.title("Vergleich unterschiedlicher Fehlerfunktionen")
    plt.legend()
    plt.grid(True)
    plt.show()

def generateOnePlot():
    PATH = 'Masterarbeit/data/student_kes.csv'
    #  PATH_ASSISTMENT_NSB = 'Masterarbeit/data/non_skill_builder_data_new.csv'
    prepper = utils.DataPrepper(PATH)
    # prepper = utils.DataPrepper(PATH_ASSISTMENT_NSB, assistment = True)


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
        ('einfaches Jaccard Modell', mdl1),
        ('erweitertes Jaccard Modell', mdl2),
        ('kombiniertes Modell', mdl3),
    ], numOfTestStudents=167)

    plt.figure(figsize=(8,5))

    for i, res in enumerate(results_every_model):
        series = pd.Series(res)
        smoothed = series.rolling(window=10, min_periods=1).mean()
        cumulative = series.expanding().mean()
        plt.plot(series, label=model_names[i]) 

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

    plt.title(f" Genauigkeitskurven der unterschiedlichen Modellvarianten ")    

    # Global labels
    plt.xlabel('Anzahl der bearbeiteten Aufgaben')
    plt.ylabel('Genauigkeit der Vorhersage')

    # Single legend outside plot
    # plt.legend(loc="upper center", ncol=3)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def generateSolvingCurve():

    plt.figure(figsize=(10,6))    
    # loads the mapping df generated by the dataprepper and plots the percentages
    mapping_df = pd.read_csv("task_mapping.csv")
    mapping_df["percentage_100"] = mapping_df["percentage"] * 100 # convert the 0.1 to 10% for nicer display
    trend = pd.Series(mapping_df["percentage_100"]).expanding().mean()
    # trend = pd.Series(mapping_df["percentage_100"]).rolling(window=20, min_periods=1).mean()
    


    # rework the new_task_id to include everything
    mapping_df.sort_values(by="task_id", inplace=True)
    print(pd.factorize(mapping_df.sort_values(by="task_id")["task_id"])[0])
    mapping_df['new_task_id'] = pd.factorize(mapping_df.sort_values(by="task_id")["task_id"])[0] # this is extremly scuffed, but it works for generating the new_task_id
    mapping_df = mapping_df.sort_values("new_task_id")
    print(mapping_df)
    
    plt.plot(
        mapping_df["new_task_id"],
        mapping_df["percentage_100"],
        label="Anteil bearbeiteter Aufgaben",
        linestyle="--",
        color="black"
    )

    plt.plot(trend, label="kumulierter Durchschnitt") 

    # format the y-axis to display percentages
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())

    # set x,y to start at 0
    plt.gca().set_ylim(bottom=0)
    plt.gca().set_xlim(left=0)

    plt.title(f"Bearbeitungsquote der vorliegenden Aufgaben")    

    # Global labels
    plt.xlabel('Aufgabenindex $\it{i}$')
    
    # Generate lines for seperating the lessonsets
    plt.axvline(x=15, color='red', alpha=0.5, label="Ende des Lessonsets") # 15 ex in LS1
    plt.axvline(x=(15 + 44),color='red', alpha=0.5) # 44 ex in LS2, remaining 2 ex in LS3
    # use these lines to determine the number of tasks in each ls
    # mapping_df['lessonset'] = mapping_df['task_id'].str.extract(r'(ls\d+)', expand=False) 
    # task_counts = mapping_df['lessonset'].value_counts().sort_index()
    # print(task_counts)

    # Single legend out of the way
    plt.legend(loc="lower right")# , ncol=3)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def generateAUCsBaseline():

    PATH = 'Masterarbeit/data/student_kes.csv'
    prepper = utils.DataPrepper(PATH)
    pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
    lenOfDataset = len(pdf.columns)

    mdl1 = model_test.identityModel(lenOfDataset)

    mdl2 = model_test.diceThrow(lenOfDataset)

    mdl3 = model_test.coinFlip(lenOfDataset)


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
        ('IdentityModel (0)', mdl2),
        ('W6', mdl3),
        ('CoinFlip', mdl1)
    ], numOfTestStudents=10)

    print(f"THE RESULTS ARE IN! {results}")

    results.to_csv('Masterarbeit\py\main\Ergebnisse_Baseline.csv')

def generateAUCs():
    PATH = 'Masterarbeit/data/student_kes.csv'
    # PATH_ASSISTMENT = 'Masterarbeit/data/skill_builder_data_corrected_collapsed.csv'
    # PATH_ASSISTMENT_NSB = 'Masterarbeit/data/non_skill_builder_data_new.csv'
    prepper = utils.DataPrepper(PATH)
    # prepper = utils.DataPrepper(PATH_ASSISTMENT_NSB, assistment = True)
    print(prepper.df)
    pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
    lenOfDataset = len(pdf.columns)
    # raise AssertionError("Because I am to poor for a proper break statement")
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
    ], numOfTestStudents=167)

    print(f"THE RESULTS ARE IN! {results}")

    results.to_csv('Masterarbeit\py\main\Ergebnisse_Jaccard.csv')

def generateAUCComparison():
    jaccard = pd.read_csv('Masterarbeit\py\main\Ergebnisse_Jaccard.csv')['per_ke_auc']
    # parse the strings into dicts
    jaccard_kt = ast.literal_eval(jaccard[0]) # god forgive the cursed order inside the jaccard csv
    jaccard_kombi = ast.literal_eval(jaccard[1])
    jaccard_basic = ast.literal_eval(jaccard[2])

    # these are computed by the respecting python scripts and imported here for convinience
    dkt = {
        "Chemische Energie": 0.62815,
        "Energieversorgung (Gesellschaft)": 0.56142,
        "Elektrische Energie": 0.58552,
        "Thermische Energie": 0.54051,
        "Umwandlung": 0.63222,
        "Strahlungsenergie": 0.53718,
        "Umwandlung (Wirkungsgrad)": 0.71713,
        "Kinetische Energie": 0.53995,
        "Energieversorgung (Oekologie)": 0.62418
    }

    dkt_forget = {
        "Chemische Energie": 0.62786,
        "Energieversorgung (Gesellschaft)": 0.59138,
        "Elektrische Energie": 0.58536,
        "Thermische Energie": 0.54113,
        "Umwandlung": 0.63209,
        "Strahlungsenergie": 0.53660,
        "Umwandlung (Wirkungsgrad)": 0.71399,
        "Kinetische Energie": 0.54046,
        "Energieversorgung (Oekologie)": 0.62086
    }

    # Ordered keys
    keys = list(dkt_forget.keys())

    # or select specific ones
    # keys = ["Thermische Energie", "Elektrische Energie", "Umwandlung"]

    # Values in proper order
    bkt_vals = [dkt[k] for k in keys]
    bkt_forget_vals = [dkt_forget[k] for k in keys]
    jaccard_basic_vals = [jaccard_basic[k] for k in keys] 
    jaccard_kt_vals = [jaccard_kt[k] for k in keys]
    jaccard_kombi_vals = [jaccard_kombi[k] for k in keys]

    # Plot
    x = range(len(keys))
    width = 0.8 / 5

    plt.figure(figsize=(8, 5))
    plt.bar([i - 2 * width for i in x], bkt_vals, width, label="BKT")
    plt.bar([i -  width for i in x], bkt_forget_vals, width, label="BKT+forget")
    plt.bar(x, jaccard_basic_vals, width, label="Jaccard (basis)")
    plt.bar([i + width for i in x], jaccard_kt_vals, width, label="Jaccard (KT)")
    plt.bar([i + 2 * width for i in x], jaccard_kombi_vals, width, label="Jaccard (Kombi)")

    plt.xticks(x, keys, rotation=90)
    plt.title("Vergleich der AUC-Werte pro Knowledge Element")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

def generateAUCBaselineComparison():
    # load the baselines
    baselines = pd.read_csv('Masterarbeit\py\main\Ergebnisse_Baseline.csv')['per_ke_auc']
    # load only one jaccard
    jaccard = pd.read_csv('Masterarbeit\py\main\Ergebnisse_Jaccard.csv')['per_ke_auc']
    # parse the strings into dicts
    jaccard_basic = ast.literal_eval(jaccard[2]) # god forgive the cursed order inside the jaccard csv
    identity = ast.literal_eval(baselines[0]) 
    dice = ast.literal_eval(baselines[1]) 
    coinflip = ast.literal_eval(baselines[2]) 


    dkt = {
        "Chemische Energie": 0.62815,
        "Energieversorgung (Gesellschaft)": 0.56142,
        "Elektrische Energie": 0.58552,
        "Thermische Energie": 0.54051,
        "Umwandlung": 0.63222,
        "Strahlungsenergie": 0.53718,
        "Umwandlung (Wirkungsgrad)": 0.71713,
        "Kinetische Energie": 0.53995,
        "Energieversorgung (Oekologie)": 0.62418
    }


    # Ordered keys
    keys = list(dkt.keys())

    # or select specific ones
    # keys = ["Thermische Energie", "Elektrische Energie", "Umwandlung"]

    # Values in proper order
    bkt_vals = [dkt[k] for k in keys]
    jaccard_basic_vals = [jaccard_basic[k] for k in keys] 
    identity_vals = [identity[k] for k in keys] 
    dice_vals = [dice[k] for k in keys] 
    coinflip_vals = [coinflip[k] for k in keys] 
    

    # Plot
    x = range(len(keys))
    width = 0.8 / 5

    plt.figure(figsize=(8, 5))
    plt.bar([i - 2 * width for i in x], bkt_vals, width, label="BKT")
    plt.bar([i -  width for i in x], jaccard_basic_vals, width, label="Jaccard (basis)")
    plt.bar(x, identity_vals, width, label="Identity-Modell")
    plt.bar([i + width for i in x], dice_vals, width, label="DiceThrow (W6)")
    plt.bar([i + 2 * width for i in x], coinflip_vals, width, label="CoinFlip (W2)")

    plt.xticks(x, keys , rotation=90)
    plt.title("Vergleich der AUC-Werte pro Knowledge Element mit den Baseline-Modellen")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()



# generateAUCs()
# generateAUCsBaseline()
generateAUCBaselineComparison()
# generateAUCComparison()
# generateErrorFunctionPlot()
# generateBucketMethodMatrix()

# generateOnePlot() 
# generateSolvingCurve()