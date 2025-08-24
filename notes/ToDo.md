## ToDo: (Stand: 29.07.2025)
- Neues Modell entwickeln, welches eine Vorhersage getrennt nach KEs machen kann
    - Welche KEs wurden bereits gezeigt?
    - Wie oft wurde das KE gezeigt?
    - Wie viele Chancen gab es, die KEs zu zeigen?
    - Momentanes Problem: Wenn Index=0, zieht Vorhersage stark nach unten (da gewichtete Summe stattfindet)

- Simulation laufen lassen, bei der nur die nächste und nicht alle weiteren Aufgaben vorhergesagt werden (?)

- Benchmark-Modell einpflegen
    - Nimm den Mittelwert aller bereits gesehenen Aufgaben
    - Gehe davon aus, dass der Mittelwert das Ergebnis alle weiteren Aufgaben ist
    - Idee: wie gut kann ein naiver Ansatz funktionieren, der nicht auf die Einteilung nach KEs basiert.

- Clustering des DKT-Modells implementieren (?)
    - Man nehme die LPs oder die summierten KEs als Metrik, ob eine Aufgabe erfolgreich gelöst wurde
    - Latenter Raum muss eigenständig herausgelöst und interpretiert werden
    - Kosten-Nutzen?

- Geschichte/roter Faden der Masterarbeit entwickeln und ausformulieren. Wie passen die einzelnen Punkte sinnvoll zusammen?