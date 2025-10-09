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

<div style="page-break-after: always;"></div>

## Stand (01.10.2025)

- Theoretischer Hintergrund überarbeiten
    - II.1 wechseln zu "Science Literacy" oder "Kompetenz". 
        - Kompetenz ist gegliedert zu Core Ideas, Beispiel Energie: 4 Konzepte etc
    - II.2 Learning Progressions, hier Teile aus II.1 überführen
        - Wie funktionieren Learning Progressions? Dann wieder Beispiel Energie
    - II.3 Learning Progression Analytics, mit Knowledge Tracing Problem zusammenführen
    - II.4 wird Forschungsfragen, der Jaccard Index geht in den Methodenteil

-  Methoden überarbeiten
    - III.1 wird zu "Kontext"
        - ALICE und UE erklären, vom Groben ins Feine
    - III.2 dann Datengrundlage
        - konkrete Daten, auf denen gearbeitet wurde. Warum die und nicht andere? Besonderheiten der Daten
    - III.3 Verfahren, hier Jaccard-Index, BKT, DKT, Knowledge Tracing Erweiterung aufsummieren
        - welche Verfahren gibt es?
        - Welche wurden ausgewählt? Warum?
    - III.4 Vorgehensweise, hier Simulation einbauen
        - Wie wurden die Verfahren eingebaut/implementiert?
        - Wie wurden sie getestet? -> Simulation einbetten

- Ergebnissteil überarbeiten
    - IV.1 "Vergleich der Verschiedenen Verfahren"? Auch Vergleich der beiden Jaccard-Ansätze möglich
    - IV.2 und IV.3 kann bleiben
    - IV.4 "Einordnung mit BKT/DKT" wäre auch möglich, wenn IV.1 nicht bereits abdeckt.

- Überschriften polieren
    - sollten ansprechend, präzise sein

- Datengrundlage (III.2) mit neuen Daten ausstatten
    - Tobi schickt Mail, dann Einzelheiten einarbeiten
    - Plot der Bearbeitungsquote tatsächlich die Quote plotten lassen?
        - Erläuterung der Kurve durch Lessons, Schulalltag kommt manchmal dazwischen, "frischer Einstieg" am Anfang der Lesson etc.

- Python-Programm finishen
    - Jaccard-Modelle als Klassifikator laufen lassen
    - ROC/AUC erstellen und als Tabelle ausgeben
    - mit DKT und BKT-Modellen vergleichen

- Ergebnisteil finishen
    - Überlagerung der Ergebniskurve mit Anzeigen, wann welche Lesson zuende ist etc.
    - Vergleich der Fehlerfunktionen finalisieren
    - DKT/BKT einbauen
- Diskussionsteil schreiben
    - verdeutlichen, was die Eigenleistung gewesen ist! Nicht nur alles in einen Topf schmeißen, Fokus liegt auf Jaccard

- Grafiken überarbeiten
    - einheitliches Farbschema
    - Überschriften spezifizieren

- ggf, Grafiken erstellen
    - Funktionsweise des Jaccard-Modells
    - Funktionsweise der Erweiterung?