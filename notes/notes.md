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

# Verfahren

Die Erweiterung zum Knowledge Tracing

Diese Basisversion ist mathematisch simpel, weist jedoch mehrere Einschränkungen auf. Bei der Vorhersage, die allein auf einem Ähnlichkeitswert zwischen Aufgaben basiert, gehen Informationen über die Lernentwicklung in einzelnen Knowledge Elements verloren. Das Modell behandelt alle Aufgaben und KEs gleich und kann somit individuelle Lernfortschritte nicht abbilden.

Dies steht im Widerspruch zu einer zentralen Annahme des Lernens: Lernende, die in der Vergangenheit ein bestimmtes Knowledge Element (KE) erfolgreich bearbeitet haben, werden mit hoher Wahrscheinlichkeit auch zukünftig gute Leistungen in diesem Bereich zeigen. Daher ist es sinnvoll, die Wissensentwicklung differenzierter über die einzelnen Knowledge Elements hinweg zu betrachten und die Prognose dadurch dynamischer und individueller zu gestalten.

Das erweiterte Modell verfolgt daher die KEs der bereits bearbeiteten Aufgaben. Für jedes KE werden die bisherigen Vorkommen gezählt sowie die zugehörigen Scores des Lernenden kumuliert. Für eine neue Aufgabe kann erneut durch eine gewichtete Summe der bisher erreichten KE-Scores eine Vorhersage gebildet werden. Dabei dienen die Häufigkeiten der jeweiligen KEs – also der Grad ihrer bisherigen Bearbeitung („Mastery“) – als Gewichte. Der resultierende Wert wird anschließend mit dem Wert der Basis-Version verrechnet.

Bayesian und Deep Knowledge Tracing

Neben den beschriebenen Jaccard-basierten Ansätzen wurden zur Einordnung zwei weitere, in der Literatur etablierte Modelle implementiert und zum Vergleich herangezogen: das klassische Bayesian Knowledge Tracing (BKT) nach Corbett und Anderson (1995) sowie die moderne Erweiterung Deep Knowledge Tracing (DKT) nach Piech et al. (2015).

Beim BKT wird die Wissensentwicklung in einem Markov-Modell erfasst. Jedes lernbare Element (in der Originalarbeit als „Coding Rule“ bezeichnet) kann sich in zwei Zuständen befinden: erlernt oder nicht erlernt. Das Erlernen eines Elements erfolgt entweder vor der Aufgabenbearbeitung (z. B. durch einen Einführungstext) oder während einer geeigneten Lerngelegenheit (z. B. beim Bearbeiten einer Aufgabe). Ein Vergessen wird in der ursprünglichen Modellvariante nicht berücksichtigt.

Während der Aufgabenbearbeitung erfasst das BKT-Modell die Wahrscheinlichkeit, mit der ein Element bereits erlernt wurde – also den Übergang vom nicht-erlernten zum erlernten Zustand. Dabei werden zwei typische Fehlerquellen berücksichtigt: Ein Lernender kann trotz Kenntnis eines Elements eine Aufgabe falsch lösen („Slip“) oder eine Aufgabe richtig beantworten, obwohl er das Element noch nicht beherrscht („Guess“).

Das DKT erweitert diesen Ansatz grundlegend. Piech et al. (2015) gehen davon aus, dass Lernen nicht binär („gelernt“/„nicht gelernt“) abgebildet werden kann, sondern von einer Vielzahl weiterer Faktoren wie Material, Kontext oder Zeitpunkt abhängt. Um diese komplexen Abhängigkeiten zu modellieren, setzt DKT auf Recurrent Neural Networks (RNNs), die aus den Sequenzen von Schülerlösungen latente Abhängigkeitsstrukturen und Zusammenhänge erlernen können. Damit entfällt die manuelle Codierung von Aufgaben in KEs – das Modell lernt die relevanten Wissenseinheiten direkt aus den Rohdaten („End-to-End Learning“, vgl. LeCun et al., 2015).
