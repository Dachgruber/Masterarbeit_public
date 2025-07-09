# Analyse der Überschneidung der Knowledge Elements
Die Knowledge Elements (KEs) werden in einer Menge pro Aufgabe gruppiert. Die Aufgaben werden paarweise verglichen. Die Überschneidung der Mengen zweier Aufgaben wird über den Jaccard-Index angegeben:

![alt text](image.png)

Hoher Jaccard-Index: Die Aufgaben haben eine hohe inhaltliche Überschneidung. Das bedeutet, das wenig inhaltlich neues gelernt wird. Solche Aufgaben sind üblicherweise Transfer- oder Wiederholungsaufgaben. Es kOennen auch Erweiterungsaufgaben sein, di im gleichen Knowledge Elemnt eine neue Subdomäne erOeffnet.

Niedriger Jaccard-Index: Die Aufgaben haben eine niedrige inhaltliche Überschneidung. Das bedeutet, dass wenig inhaltliches Wissen aus vorherigen Aufgaben übertragen werden kann. Solche Aufgaben sind häufig Erarbeitungs- oder Einührungsaufgaben in einem neuen Kontext.

# Analyse der Korrelationen:
Die Performanz in den Aufgaben wird über die Scores bestimmt. Dafür werden für jeden Schüler/jede Schüler:in alle erreichten Scores pro Aufgabe summiert. Über alle Schüler hinweg wird eine Korrelationsanalyse (Pearson, default von pandas) durchgeführt.

Hohe Korrelation: Die Aufgabenleistungen scheinen empirisch zusammenzuhängen. Die gute Bearbeitung einer Aufgabe setzt die gute Bearbeitung einer anderen Aufgabe voraus. Hohe negative Korrelation entspricht genau dem Gegenteil: eine gute Leistung in einer Aufgabe bedeutet eine besonders schlechte Leistung in einer anderen Aufgabe - dieser Fall ist schwer zu interpretieren.

Niedrige Korrelation: Die Aufgabenleistungen sind weitesgehend unabhängig voneinander. Das bedeutet, dass die Leistung einer Aufgabe nicht die Leistung einer anderen Aufgabe vorhersagen kann.

# Analyse von Korrelationen und Jaccard-Indices
Die Korrelationen und Jaccard-Indices werden zusammengeführt. Der entstandene Datensatz wird in 4 Becher eingeteilt: Hohe Jaccard und Korrelation, Niedrige Jaccard und Korrelation sowie beide Mischfälle.

Hohe Jaccard-Index und Korrelation: Die Aufgaben haben eine 

