from collections import defaultdict
import pandas as pd

PATH = 'Masterarbeit/data/student_kes.csv'
df = pd.read_csv(PATH)
df['correct'] = (df['Score']>=1).astype(int) # implements a boolean (0/1) to mark the correctly answered questions

# convert this df to make use of the pykt-toolkit
sequences = defaultdict(lambda: {"skills": [], "responses": []})

for _, row in df.iterrows():
    sequences[row['sid']]["skills"].append(str(row['KEs']))
    sequences[row['sid']]["responses"].append(str(row['correct']))

# Save to file
with open("dkt_input.csv", "w") as f:
    f.write("user_id,skill_sequence,response_sequence\n")
    for sid, seq in sequences.items():
        skill_seq = " ".join(seq["skills"])
        resp_seq = " ".join(seq["responses"])
        f.write(f"{sid},{skill_seq},{resp_seq}\n")