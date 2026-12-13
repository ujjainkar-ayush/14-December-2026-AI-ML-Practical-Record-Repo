# AIML Practical Record

**Sant Gadge Baba Amravati University**  
Department of Computer Science & Engg.  
M.Sc. II, Semester III (Winter 2026)  
Subject: AIML

## Requirements

```bash
pip install numpy scipy pandas matplotlib scikit-learn
```

Python 3.8 or above is recommended. Each program is a separate script and can be run with `python filename.py`.

## Index

### Part A: Artificial Intelligence

1. Implementation of Water Jug problem.
2. Implementation of Missionaries and Cannibals problem.
3. Implementation of Tic-Tac-Toe game.
4. Implementation of Tower of Hanoi Problem.
5. Implementation of 8 queen problem.

### Part B: Machine Learning

1. The probability that it is Friday and that a student is absent is 3%. Since there are...
2. Extract the data from database using python
3. Implement k-nearest neighbor's classification using python.
4. Given the following data, which specify classifications for nine combinations of VAR1...
5. The following training examples map descriptions of individuals onto high, medium and...
6. Implement linear regression using python
7. Implementation of Python basic Libraries such as Math, Numpy and Scipy
8. Implementation of Python Libraries for ML application such as Pandas and Matplotlib
9. Creation AND Loading different datasets in Python.
10. Write a python program to compute Mean, Median, Mode, Variance and Standard Deviation...
11. Implementation of Find S Algorithm
12. Implementation of Candidate elimination Algorithm
13. Write a program to implement simple Linear Regression and Plot the graph
14. Implement naive bayes theorem to classify the English text
15. Implement an algorithm to demonstrate the significance of genetic algorithm
16. Implement the finite words classification system using Back-propagation algorithm.

---

## Part A: Artificial Intelligence

### Practical 1

**1. Aim:** Implementation of Water Jug problem.

**2. Concept:** The Water Jug problem is a classic state-space search problem. Given two jugs of fixed capacities (here 4 L and 3 L) and an unlimited water supply, the goal is to measure an exact quantity (here 2 L). A state is the pair (water in jug A, water in jug B). The allowed operations are filling a jug, emptying a jug, and pouring one jug into the other until the source is empty or the destination is full. Breadth-First Search (BFS) explores states level by level, so it always finds the solution with the fewest moves.

**3. Program:**

```python
from collections import deque

def water_jug(cap_a, cap_b, target):
    start = (0, 0)
    queue = deque([(start, [start])])
    visited = {start}
    while queue:
        (a, b), path = queue.popleft()
        if a == target or b == target:
            return path
        pour_ab = min(a, cap_b - b)
        pour_ba = min(b, cap_a - a)
        moves = [
            (cap_a, b),
            (a, cap_b),
            (0, b),
            (a, 0),
            (a - pour_ab, b + pour_ab),
            (a + pour_ba, b - pour_ba),
        ]
        for state in moves:
            if state not in visited:
                visited.add(state)
                queue.append((state, path + [state]))
    return None

solution = water_jug(4, 3, 2)
print("Jug capacities: 4 litres and 3 litres, target = 2 litres")
print("Steps (jug A, jug B):")
for step, state in enumerate(solution):
    print(f"Step {step}: {state}")
print("Total moves:", len(solution) - 1)
```

**4. Output:**

```text
Jug capacities: 4 litres and 3 litres, target = 2 litres
Steps (jug A, jug B):
Step 0: (0, 0)
Step 1: (0, 3)
Step 2: (3, 0)
Step 3: (3, 3)
Step 4: (4, 2)
Total moves: 4
```

---

### Practical 2

**1. Aim:** Implementation of Missionaries and Cannibals problem.

**2. Concept:** Three missionaries and three cannibals must cross a river using a boat that carries at most two people. At no point may cannibals outnumber missionaries on either bank (unless there are no missionaries there), otherwise the missionaries are eaten. A state is (missionaries on left bank, cannibals on left bank, boat position). BFS is used to search the state space, and unsafe states are rejected, which gives the shortest sequence of crossings.

**3. Program:**

```python
from collections import deque

def is_safe(m, c):
    if m < 0 or c < 0 or m > 3 or c > 3:
        return False
    if m > 0 and m < c:
        return False
    if (3 - m) > 0 and (3 - m) < (3 - c):
        return False
    return True

def solve():
    start = (3, 3, 1)
    goal = (0, 0, 0)
    boat_moves = [(1, 0), (2, 0), (0, 1), (0, 2), (1, 1)]
    queue = deque([(start, [start])])
    visited = {start}
    while queue:
        (m, c, boat), path = queue.popleft()
        if (m, c, boat) == goal:
            return path
        for dm, dc in boat_moves:
            if boat == 1:
                nxt = (m - dm, c - dc, 0)
            else:
                nxt = (m + dm, c + dc, 1)
            if is_safe(nxt[0], nxt[1]) and nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None

path = solve()
print("State format: (Missionaries on left, Cannibals on left, Boat side)")
for i, state in enumerate(path):
    side = "Left" if state[2] == 1 else "Right"
    print(f"Step {i}: {state}  boat on {side} bank")
print("Total crossings:", len(path) - 1)
```

**4. Output:**

```text
State format: (Missionaries on left, Cannibals on left, Boat side)
Step 0: (3, 3, 1)  boat on Left bank
Step 1: (3, 1, 0)  boat on Right bank
Step 2: (3, 2, 1)  boat on Left bank
Step 3: (3, 0, 0)  boat on Right bank
Step 4: (3, 1, 1)  boat on Left bank
Step 5: (1, 1, 0)  boat on Right bank
Step 6: (2, 2, 1)  boat on Left bank
Step 7: (0, 2, 0)  boat on Right bank
Step 8: (0, 3, 1)  boat on Left bank
Step 9: (0, 1, 0)  boat on Right bank
Step 10: (1, 1, 1)  boat on Left bank
Step 11: (0, 0, 0)  boat on Right bank
Total crossings: 11
```

---

### Practical 3

**1. Aim:** Implementation of Tic-Tac-Toe game.

**2. Concept:** Tic-Tac-Toe is a two-player, zero-sum, perfect-information game on a 3x3 grid. The computer uses the Minimax algorithm: it recursively explores every possible continuation of the game, assuming X tries to maximise the score (+1 win, 0 draw, -1 loss) and O tries to minimise it, and then picks the move with the best guaranteed outcome. In the demonstration below, the minimax computer plays X against a random player O (a fixed random seed keeps the output repeatable).

**3. Program:**

```python
import random

WIN_LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]

def show(board):
    for i in range(0, 9, 3):
        print(" | ".join(board[i:i+3]))
        if i < 6:
            print("--+---+--")
    print()

def winner(board):
    for a, b, c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None

def minimax(board, player):
    win = winner(board)
    if win == "X":
        return 1, None
    if win == "O":
        return -1, None
    if " " not in board:
        return 0, None
    best_move = None
    if player == "X":
        best = -2
        for i in range(9):
            if board[i] == " ":
                board[i] = "X"
                score, _ = minimax(board, "O")
                board[i] = " "
                if score > best:
                    best, best_move = score, i
    else:
        best = 2
        for i in range(9):
            if board[i] == " ":
                board[i] = "O"
                score, _ = minimax(board, "X")
                board[i] = " "
                if score < best:
                    best, best_move = score, i
    return best, best_move

random.seed(7)
board = [" "] * 9
turn = "O"
print("Computer (X, minimax) vs Random player (O)\n")
while True:
    if turn == "X":
        _, move = minimax(board, "X")
    else:
        move = random.choice([i for i in range(9) if board[i] == " "])
    board[move] = turn
    print(f"{turn} plays position {move}")
    show(board)
    if winner(board) or " " not in board:
        break
    turn = "X" if turn == "O" else "O"

result = winner(board)
print("Result:", f"{result} wins" if result else "Draw")
```

**4. Output:**

```text
Computer (X, minimax) vs Random player (O)

O plays position 5
  |   |  
--+---+--
  |   | O
--+---+--
  |   |  

X plays position 2
  |   | X
--+---+--
  |   | O
--+---+--
  |   |  

O plays position 1
  | O | X
--+---+--
  |   | O
--+---+--
  |   |  

X plays position 3
  | O | X
--+---+--
X |   | O
--+---+--
  |   |  

O plays position 7
  | O | X
--+---+--
X |   | O
--+---+--
  | O |  

X plays position 4
  | O | X
--+---+--
X | X | O
--+---+--
  | O |  

O plays position 8
  | O | X
--+---+--
X | X | O
--+---+--
  | O | O

X plays position 6
  | O | X
--+---+--
X | X | O
--+---+--
X | O | O

Result: X wins
```

---

### Practical 4

**1. Aim:** Implementation of Tower of Hanoi Problem.

**2. Concept:** The Tower of Hanoi puzzle has three pegs and n disks of different sizes stacked on one peg in decreasing size. The goal is to move all disks to another peg, moving one disk at a time and never placing a larger disk on a smaller one. It is solved naturally by recursion: move n-1 disks to the auxiliary peg, move the largest disk to the target peg, then move the n-1 disks from the auxiliary peg onto the target. The minimum number of moves is 2^n - 1.

**3. Program:**

```python
moves = 0

def hanoi(n, source, target, auxiliary):
    global moves
    if n == 0:
        return
    hanoi(n - 1, source, auxiliary, target)
    moves += 1
    print(f"Move {moves}: disk {n} from {source} to {target}")
    hanoi(n - 1, auxiliary, target, source)

n = 3
print(f"Tower of Hanoi with {n} disks\n")
hanoi(n, "A", "C", "B")
print("\nTotal moves:", moves)
print("Minimum moves (2^n - 1):", 2 ** n - 1)
```

**4. Output:**

```text
Tower of Hanoi with 3 disks

Move 1: disk 1 from A to C
Move 2: disk 2 from A to B
Move 3: disk 1 from C to B
Move 4: disk 3 from A to C
Move 5: disk 1 from B to A
Move 6: disk 2 from B to C
Move 7: disk 1 from A to C

Total moves: 7
Minimum moves (2^n - 1): 7
```

---

### Practical 5

**1. Aim:** Implementation of 8 queen problem.

**2. Concept:** The 8 Queens problem asks for a placement of eight queens on an 8x8 chessboard so that no two queens attack each other, meaning no two share the same row, column or diagonal. It is solved with backtracking: queens are placed row by row, and whenever a placement leads to a conflict the algorithm backtracks and tries the next column. There are 92 distinct solutions.

**3. Program:**

```python
N = 8
solutions = []

def is_safe(cols, row, col):
    for r in range(row):
        c = cols[r]
        if c == col or abs(c - col) == abs(r - row):
            return False
    return True

def place(cols, row):
    if row == N:
        solutions.append(cols[:])
        return
    for col in range(N):
        if is_safe(cols, row, col):
            cols.append(col)
            place(cols, row + 1)
            cols.pop()

place([], 0)
print("Total solutions for 8 queens:", len(solutions))
print("\nFirst solution (column of queen in each row):", solutions[0])
print()
for r in range(N):
    print(" ".join("Q" if solutions[0][r] == c else "." for c in range(N)))
```

**4. Output:**

```text
Total solutions for 8 queens: 92

First solution (column of queen in each row): [0, 4, 7, 5, 2, 6, 1, 3]

Q . . . . . . .
. . . . Q . . .
. . . . . . . Q
. . . . . Q . .
. . Q . . . . .
. . . . . . Q .
. Q . . . . . .
. . . Q . . . .
```

---

## Part B: Machine Learning

### Practical 1

**1. Aim:** The probability that it is Friday and that a student is absent is 3%. Since there are 5 school days in a week, the probability that it is Friday is 20%. What is the probability that a student is absent given that today is Friday? Apply Baye's rule in python to get the result.(Ans: 15%)

**2. Concept:** Bayes' rule (conditional probability) states P(A|B) = P(A and B) / P(B), or equivalently P(A|B) = P(B|A) x P(A) / P(B). It lets us update the probability of an event when we learn that another event has occurred. Here, A = student is absent and B = today is Friday.

**3. Program:**

```python
p_friday_and_absent = 0.03
p_friday = 0.20

p_absent_given_friday = p_friday_and_absent / p_friday

print("P(Friday and Absent) =", p_friday_and_absent)
print("P(Friday)            =", p_friday)
print("P(Absent | Friday) = P(Friday and Absent) / P(Friday)")
print(f"P(Absent | Friday) = {p_absent_given_friday:.2f} = {p_absent_given_friday * 100:.0f}%")
```

**4. Output:**

```text
P(Friday and Absent) = 0.03
P(Friday)            = 0.2
P(Absent | Friday) = P(Friday and Absent) / P(Friday)
P(Absent | Friday) = 0.15 = 15%
```

---

### Practical 2

**1. Aim:** Extract the data from database using python

**2. Concept:** Python connects to databases through DB-API modules. The built-in sqlite3 module works with SQLite, a lightweight file-based database. The usual steps are: connect to the database, create a cursor, execute SQL queries, fetch the results, and close the connection. Pandas can also run an SQL query directly into a DataFrame with read_sql_query().

**3. Program:**

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect("students.db")
cur = conn.cursor()

cur.execute("DROP TABLE IF EXISTS student")
cur.execute("""
    CREATE TABLE student (
        roll_no INTEGER PRIMARY KEY,
        name TEXT,
        department TEXT,
        marks REAL
    )
""")

records = [
    (1, "Amit", "CSE", 78.5),
    (2, "Neha", "CSE", 85.0),
    (3, "Rahul", "IT", 69.0),
    (4, "Priya", "IT", 91.5),
    (5, "Karan", "CSE", 74.0),
]
cur.executemany("INSERT INTO student VALUES (?, ?, ?, ?)", records)
conn.commit()

print("All records using cursor:")
cur.execute("SELECT * FROM student")
for row in cur.fetchall():
    print(row)

print("\nStudents with marks above 75 using pandas:")
df = pd.read_sql_query("SELECT * FROM student WHERE marks > 75", conn)
print(df)

print("\nAverage marks by department:")
print(pd.read_sql_query("SELECT department, AVG(marks) AS avg_marks FROM student GROUP BY department", conn))

conn.close()
```

**4. Output:**

```text
All records using cursor:
(1, 'Amit', 'CSE', 78.5)
(2, 'Neha', 'CSE', 85.0)
(3, 'Rahul', 'IT', 69.0)
(4, 'Priya', 'IT', 91.5)
(5, 'Karan', 'CSE', 74.0)

Students with marks above 75 using pandas:
   roll_no   name department  marks
0        1   Amit        CSE   78.5
1        2   Neha        CSE   85.0
2        4  Priya         IT   91.5

Average marks by department:
  department  avg_marks
0        CSE  79.166667
1         IT  80.250000
```

---

### Practical 3

**1. Aim:** Implement k-nearest neighbor's classification using python.

**2. Concept:** k-Nearest Neighbours (k-NN) is a simple, instance-based supervised learning algorithm. To classify a new sample it finds the k closest training samples (usually by Euclidean distance) and assigns the class that is most common among them. There is no explicit training phase, and the choice of k controls the bias-variance trade-off. This program uses the Iris dataset with k = 5.

**3. Program:**

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

sample = [[5.1, 3.5, 1.4, 0.2]]
print("Prediction for", sample[0], "->", iris.target_names[model.predict(sample)[0]])
```

**4. Output:**

```text
Training samples: 105
Testing samples : 45
Accuracy: 0.9778

Confusion Matrix:
[[15  0  0]
 [ 0 15  0]
 [ 0  1 14]]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.94      1.00      0.97        15
   virginica       1.00      0.93      0.97        15

    accuracy                           0.98        45
   macro avg       0.98      0.98      0.98        45
weighted avg       0.98      0.98      0.98        45

Prediction for [5.1, 3.5, 1.4, 0.2] -> setosa
```

---

### Practical 4

**1. Aim:** Given the following data, which specify classifications for nine combinations of VAR1 and VAR2 predict a classification for a case where VAR1=0.906 and VAR2=0.606, using the result of k-means clustering with 3 means (i.e., 3 centroids)

**2. Concept:** k-means is an unsupervised clustering algorithm that partitions data into k clusters by repeatedly assigning each point to the nearest centroid and recomputing each centroid as the mean of its points, until the centroids stop moving. To use it for classification, each cluster is given the majority class of its members, and a new case is assigned the class of the cluster whose centroid is nearest. The practical list does not include the data table, so the standard nine-point dataset for this problem is used (VAR1, VAR2, class): (1.713, 1.586, 0), (0.180, 1.786, 1), (0.353, 1.240, 1), (0.940, 1.566, 0), (1.486, 0.759, 1), (1.266, 1.106, 0), (1.540, 0.419, 1), (0.459, 1.799, 1), (0.773, 0.186, 1). Replace the array in the program if your table differs.

**3. Program:**

```python
import numpy as np
from sklearn.cluster import KMeans

data = np.array([
    [1.713, 1.586, 0],
    [0.180, 1.786, 1],
    [0.353, 1.240, 1],
    [0.940, 1.566, 0],
    [1.486, 0.759, 1],
    [1.266, 1.106, 0],
    [1.540, 0.419, 1],
    [0.459, 1.799, 1],
    [0.773, 0.186, 1],
])
X = data[:, :2]
y = data[:, 2].astype(int)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = kmeans.fit_predict(X)

print("Centroids:")
for i, c in enumerate(kmeans.cluster_centers_):
    print(f"Cluster {i}: VAR1={c[0]:.3f}, VAR2={c[1]:.3f}")

cluster_class = {}
print("\nCluster membership:")
for k in range(3):
    members = np.where(labels == k)[0]
    classes = y[members]
    majority = np.bincount(classes).argmax()
    cluster_class[k] = majority
    print(f"Cluster {k}: points {members.tolist()}, classes {classes.tolist()} -> majority class {majority}")

new_point = np.array([[0.906, 0.606]])
cluster = kmeans.predict(new_point)[0]
print("\nNew case: VAR1=0.906, VAR2=0.606")
print("Assigned to cluster:", cluster)
print("Predicted class:", cluster_class[cluster])
```

**4. Output:**

```text
Centroids:
Cluster 0: VAR1=1.266, VAR2=0.455
Cluster 1: VAR1=1.306, VAR2=1.419
Cluster 2: VAR1=0.331, VAR2=1.608

Cluster membership:
Cluster 0: points [4, 6, 8], classes [1, 1, 1] -> majority class 1
Cluster 1: points [0, 3, 5], classes [0, 0, 0] -> majority class 0
Cluster 2: points [1, 2, 7], classes [1, 1, 1] -> majority class 1

New case: VAR1=0.906, VAR2=0.606
Assigned to cluster: 0
Predicted class: 1
```

---

### Practical 5

**1. Aim:** The following training examples map descriptions of individuals onto high, medium and low credit-worthiness. Input attributes are (from left to right) income, recreation, job, status, age-group, home-owner. Find the unconditional probability of ‘golf’ and the conditional probability of ‘single’ given ‘medRisk’ in the dataset.

**2. Concept:** An unconditional (marginal) probability is the relative frequency of an event in the whole dataset, P(A) = count(A) / total. A conditional probability restricts the dataset to the cases where the condition holds, P(A|B) = count(A and B) / count(B). The practical list does not include the credit-worthiness table, so a 14-record sample dataset with the same attributes is used. Replace the rows in the program with the table given by your teacher to get the answer for that table.

**3. Program:**

```python
import pandas as pd

columns = ["income", "recreation", "job", "status", "age_group", "home_owner", "risk"]
rows = [
    ["0_15K",   "stamps", "manual",     "married", "young",  "no",  "highRisk"],
    ["0_15K",   "golf",   "manual",     "single",  "young",  "no",  "highRisk"],
    ["0_15K",   "stamps", "unemployed", "single",  "middle", "no",  "highRisk"],
    ["15_35K",  "golf",   "manual",     "single",  "young",  "no",  "medRisk"],
    ["15_35K",  "stamps", "skilled",    "single",  "middle", "yes", "medRisk"],
    ["15_35K",  "golf",   "skilled",    "married", "middle", "no",  "medRisk"],
    ["15_35K",  "tennis", "skilled",    "single",  "old",    "yes", "medRisk"],
    ["15_35K",  "golf",   "manual",     "married", "old",    "yes", "medRisk"],
    ["15_35K",  "stamps", "skilled",    "single",  "young",  "no",  "medRisk"],
    ["over35K", "golf",   "skilled",    "married", "middle", "yes", "lowRisk"],
    ["over35K", "tennis", "professional","married","middle", "yes", "lowRisk"],
    ["over35K", "golf",   "professional","single", "old",    "yes", "lowRisk"],
    ["over35K", "stamps", "professional","married","old",    "yes", "lowRisk"],
    ["over35K", "golf",   "skilled",    "single",  "middle", "yes", "lowRisk"],
]
df = pd.DataFrame(rows, columns=columns)
print(df, "\n")

total = len(df)
golf_count = (df["recreation"] == "golf").sum()
p_golf = golf_count / total
print(f"Records with recreation = golf: {golf_count} out of {total}")
print(f"P(golf) = {golf_count}/{total} = {p_golf:.4f}\n")

med = df[df["risk"] == "medRisk"]
single_med = (med["status"] == "single").sum()
p_single_given_med = single_med / len(med)
print(f"Records with medRisk: {len(med)}")
print(f"medRisk records with status = single: {single_med}")
print(f"P(single | medRisk) = {single_med}/{len(med)} = {p_single_given_med:.4f}")
```

**4. Output:**

```text
     income recreation           job   status age_group home_owner      risk
0     0_15K     stamps        manual  married     young         no  highRisk
1     0_15K       golf        manual   single     young         no  highRisk
2     0_15K     stamps    unemployed   single    middle         no  highRisk
3    15_35K       golf        manual   single     young         no   medRisk
4    15_35K     stamps       skilled   single    middle        yes   medRisk
5    15_35K       golf       skilled  married    middle         no   medRisk
6    15_35K     tennis       skilled   single       old        yes   medRisk
7    15_35K       golf        manual  married       old        yes   medRisk
8    15_35K     stamps       skilled   single     young         no   medRisk
9   over35K       golf       skilled  married    middle        yes   lowRisk
10  over35K     tennis  professional  married    middle        yes   lowRisk
11  over35K       golf  professional   single       old        yes   lowRisk
12  over35K     stamps  professional  married       old        yes   lowRisk
13  over35K       golf       skilled   single    middle        yes   lowRisk 

Records with recreation = golf: 7 out of 14
P(golf) = 7/14 = 0.5000

Records with medRisk: 6
medRisk records with status = single: 4
P(single | medRisk) = 4/6 = 0.6667
```

---

### Practical 6

**1. Aim:** Implement linear regression using python

**2. Concept:** Linear regression is a supervised learning technique that models the relationship between one or more input features and a continuous output as a linear equation, y = b0 + b1x1 + b2x2 + ... The coefficients are found by minimising the sum of squared errors (least squares). Model quality is measured with R-squared and mean squared error. This program fits a multiple linear regression predicting house price (in lakhs) from area and number of bedrooms.

**3. Program:**

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

X = np.array([
    [1200, 2], [1500, 3], [1700, 3], [2000, 4],
    [2300, 4], [2600, 5], [2900, 5], [3200, 6],
])
y = np.array([150, 190, 210, 260, 290, 330, 360, 410])

model = LinearRegression()
model.fit(X, y)
pred = model.predict(X)

print("Coefficients (area, bedrooms):", np.round(model.coef_, 4))
print("Intercept:", round(model.intercept_, 4))
print("R2 score:", round(r2_score(y, pred), 4))
print("Mean squared error:", round(mean_squared_error(y, pred), 4))

new_house = [[2100, 4]]
print("\nPredicted price for area=2100, bedrooms=4:", round(model.predict(new_house)[0], 2))
```

**4. Output:**

```text
Coefficients (area, bedrooms): [ 0.1 15. ]
Intercept: -2.5
R2 score: 0.9991
Mean squared error: 6.25

Predicted price for area=2100, bedrooms=4: 267.5
```

---

### Practical 7

**1. Aim:** Implementation of Python basic Libraries such as Math, Numpy and Scipy

**2. Concept:** math provides standard mathematical functions (square root, factorial, trigonometry, logarithms). NumPy provides fast n-dimensional arrays with vectorised arithmetic and linear algebra. SciPy builds on NumPy and adds scientific tools such as linear algebra, numerical integration, optimisation and statistics. Together they form the base of the Python machine learning stack.

**3. Program:**

```python
import math
import numpy as np
from scipy import stats, linalg, integrate, optimize

print("MATH")
print("sqrt(144)   :", math.sqrt(144))
print("factorial(5):", math.factorial(5))
print("pow(2, 10)  :", math.pow(2, 10))
print("pi          :", round(math.pi, 5))
print("sin(90 deg) :", math.sin(math.radians(90)))
print("log10(1000) :", math.log10(1000))

print("\nNUMPY")
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
print("Array a:\n", a)
print("a + b:\n", a + b)
print("Matrix product a @ b:\n", a @ b)
print("Transpose of a:\n", a.T)
print("Mean of a:", a.mean())
print("arange(0, 10, 2):", np.arange(0, 10, 2))
print("linspace(0, 1, 5):", np.linspace(0, 1, 5))

print("\nSCIPY")
print("Determinant of a:", round(linalg.det(a), 4))
print("Inverse of a:\n", np.round(linalg.inv(a), 4))
area, _ = integrate.quad(lambda x: x ** 2, 0, 3)
print("Integral of x^2 from 0 to 3:", round(area, 4))
result = optimize.minimize(lambda x: (x - 3) ** 2 + 2, x0=0)
print("Minimum of (x-3)^2 + 2 at x =", round(result.x[0], 4))
data = [2, 4, 4, 4, 5, 5, 7, 9]
print("Z-scores:", np.round(stats.zscore(data), 3))
```

**4. Output:**

```text
MATH
sqrt(144)   : 12.0
factorial(5): 120
pow(2, 10)  : 1024.0
pi          : 3.14159
sin(90 deg) : 1.0
log10(1000) : 3.0

NUMPY
Array a:
 [[1 2]
 [3 4]]
a + b:
 [[ 6  8]
 [10 12]]
Matrix product a @ b:
 [[19 22]
 [43 50]]
Transpose of a:
 [[1 3]
 [2 4]]
Mean of a: 2.5
arange(0, 10, 2): [0 2 4 6 8]
linspace(0, 1, 5): [0.   0.25 0.5  0.75 1.  ]

SCIPY
Determinant of a: -2.0
Inverse of a:
 [[-2.   1. ]
 [ 1.5 -0.5]]
Integral of x^2 from 0 to 3: 9.0
Minimum of (x-3)^2 + 2 at x = 3.0
Z-scores: [-1.5 -0.5 -0.5 -0.5  0.   0.   1.   2. ]
```

---

### Practical 8

**1. Aim:** Implementation of Python Libraries for ML application such as Pandas and Matplotlib

**2. Concept:** Pandas offers the DataFrame, a table-like structure for loading, cleaning, filtering and summarising data. Matplotlib is the standard plotting library for creating line charts, bar charts, scatter plots and more. Both are used in nearly every ML workflow for data exploration and visualisation. The program saves the plots into the image file shown below the output.

**3. Program:**

```python
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = {
    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    "Sales": [250, 300, 280, 350, 420, 390],
    "Profit": [40, 55, 48, 70, 95, 82],
}
df = pd.DataFrame(data)

print("DataFrame:")
print(df)
print("\nShape:", df.shape)
print("\nSummary statistics:")
print(df.describe())
print("\nMonths with sales above 300:")
print(df[df["Sales"] > 300])

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(df["Month"], df["Sales"], marker="o", color="blue")
axes[0].set_title("Monthly Sales (Line)")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Sales")

axes[1].bar(df["Month"], df["Profit"], color="green")
axes[1].set_title("Monthly Profit (Bar)")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Profit")

axes[2].scatter(df["Sales"], df["Profit"], color="red")
axes[2].set_title("Sales vs Profit (Scatter)")
axes[2].set_xlabel("Sales")
axes[2].set_ylabel("Profit")

plt.tight_layout()
plt.savefig("pandas_matplotlib.png", dpi=100)
print("\nPlot saved as pandas_matplotlib.png")
```

**4. Output:**

```text
DataFrame:
  Month  Sales  Profit
0   Jan    250      40
1   Feb    300      55
2   Mar    280      48
3   Apr    350      70
4   May    420      95
5   Jun    390      82

Shape: (6, 3)

Summary statistics:
            Sales    Profit
count    6.000000   6.00000
mean   331.666667  65.00000
std     66.156380  21.10924
min    250.000000  40.00000
25%    285.000000  49.75000
50%    325.000000  62.50000
75%    380.000000  79.00000
max    420.000000  95.00000

Months with sales above 300:
  Month  Sales  Profit
3   Apr    350      70
4   May    420      95
5   Jun    390      82

Plot saved as pandas_matplotlib.png
```

**Graph generated:**

![pandas_matplotlib.png](pandas_matplotlib.png)

---

### Practical 9

**1. Aim:** Creation AND Loading different datasets in Python.

**2. Concept:** Datasets can be created manually (dictionaries and DataFrames), generated randomly (NumPy), generated synthetically for experiments (scikit-learn make_classification), saved to and loaded from files such as CSV, or loaded from the built-in sample datasets that ship with scikit-learn, for example Iris and Wine.

**3. Program:**

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, make_classification

print("1. Creating a dataset from a dictionary")
df = pd.DataFrame({
    "Name": ["Asha", "Bhavesh", "Chitra", "Dev"],
    "Age": [21, 23, 22, 24],
    "City": ["Amravati", "Nagpur", "Pune", "Mumbai"],
})
print(df)

print("\n2. Saving to CSV and loading it back")
df.to_csv("people.csv", index=False)
loaded = pd.read_csv("people.csv")
print(loaded)

print("\n3. Creating a random numeric dataset with NumPy")
np.random.seed(0)
random_df = pd.DataFrame(np.random.randint(10, 100, size=(4, 3)), columns=["A", "B", "C"])
print(random_df)

print("\n4. Loading the built-in Iris dataset")
iris = load_iris(as_frame=True)
print("Shape:", iris.data.shape)
print(iris.data.head(3))
print("Classes:", list(iris.target_names))

print("\n5. Loading the built-in Wine dataset")
wine = load_wine()
print("Samples:", wine.data.shape[0], "Features:", wine.data.shape[1])
print("Classes:", list(wine.target_names))

print("\n6. Generating a synthetic classification dataset")
X, y = make_classification(n_samples=100, n_features=4, n_informative=3, n_redundant=1, random_state=1)
print("X shape:", X.shape, "y shape:", y.shape)
print("Class counts:", np.bincount(y))
```

**4. Output:**

```text
1. Creating a dataset from a dictionary
      Name  Age      City
0     Asha   21  Amravati
1  Bhavesh   23    Nagpur
2   Chitra   22      Pune
3      Dev   24    Mumbai

2. Saving to CSV and loading it back
      Name  Age      City
0     Asha   21  Amravati
1  Bhavesh   23    Nagpur
2   Chitra   22      Pune
3      Dev   24    Mumbai

3. Creating a random numeric dataset with NumPy
    A   B   C
0  54  57  74
1  77  77  19
2  93  31  46
3  97  80  98

4. Loading the built-in Iris dataset
Shape: (150, 4)
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)
0                5.1               3.5                1.4               0.2
1                4.9               3.0                1.4               0.2
2                4.7               3.2                1.3               0.2
Classes: [np.str_('setosa'), np.str_('versicolor'), np.str_('virginica')]

5. Loading the built-in Wine dataset
Samples: 178 Features: 13
Classes: [np.str_('class_0'), np.str_('class_1'), np.str_('class_2')]

6. Generating a synthetic classification dataset
X shape: (100, 4) y shape: (100,)
Class counts: [50 50]
```

---

### Practical 10

**1. Aim:** Write a python program to compute Mean, Median, Mode, Variance and Standard Deviation using Datasets

**2. Concept:** Mean is the average of the values. Median is the middle value of the sorted data. Mode is the most frequent value. Variance measures the average squared deviation from the mean, and standard deviation is its square root, showing how spread out the data is. The population versions divide by n, while the sample versions divide by n - 1.

**3. Program:**

```python
import statistics
import numpy as np
import pandas as pd

data = [12, 15, 12, 18, 20, 22, 15, 12, 25, 30]
print("Dataset:", data)

print("\nUsing the statistics module")
print("Mean              :", statistics.mean(data))
print("Median            :", statistics.median(data))
print("Mode              :", statistics.mode(data))
print("Population var    :", round(statistics.pvariance(data), 4))
print("Sample variance   :", round(statistics.variance(data), 4))
print("Population std dev:", round(statistics.pstdev(data), 4))
print("Sample std dev    :", round(statistics.stdev(data), 4))

print("\nUsing NumPy")
print("Mean    :", np.mean(data))
print("Median  :", np.median(data))
print("Variance:", round(np.var(data), 4))
print("Std dev :", round(np.std(data), 4))

print("\nUsing a Pandas dataset")
df = pd.DataFrame({
    "Maths":   [78, 85, 62, 90, 85, 70],
    "Science": [65, 80, 72, 88, 80, 75],
})
print(df)
print("\nMean:\n", df.mean())
print("\nMedian:\n", df.median())
print("\nMode:\n", df.mode().iloc[0])
print("\nVariance:\n", df.var())
print("\nStandard Deviation:\n", df.std())
```

**4. Output:**

```text
Dataset: [12, 15, 12, 18, 20, 22, 15, 12, 25, 30]

Using the statistics module
Mean              : 18.1
Median            : 16.5
Mode              : 12
Population var    : 33.89
Sample variance   : 37.6556
Population std dev: 5.8215
Sample std dev    : 6.1364

Using NumPy
Mean    : 18.1
Median  : 16.5
Variance: 33.89
Std dev : 5.8215

Using a Pandas dataset
   Maths  Science
0     78       65
1     85       80
2     62       72
3     90       88
4     85       80
5     70       75

Mean:
 Maths      78.333333
Science    76.666667
dtype: float64

Median:
 Maths      81.5
Science    77.5
dtype: float64

Mode:
 Maths      85
Science    80
Name: 0, dtype: int64

Variance:
 Maths      112.266667
Science     62.266667
dtype: float64

Standard Deviation:
 Maths      10.595597
Science     7.890923
dtype: float64
```

---

### Practical 11

**1. Aim:** Implementation of Find S Algorithm

**2. Concept:** Find-S is a concept-learning algorithm that finds the most specific hypothesis consistent with the positive training examples. It starts with the most specific hypothesis, ignores all negative examples, and generalises an attribute to '?' (any value) whenever a positive example disagrees with the current hypothesis. The classic EnjoySport dataset is used.

**3. Program:**

```python
import pandas as pd

data = pd.DataFrame([
    ["Sunny", "Warm", "Normal", "Strong", "Warm", "Same", "Yes"],
    ["Sunny", "Warm", "High",   "Strong", "Warm", "Same", "Yes"],
    ["Rainy", "Cold", "High",   "Strong", "Warm", "Change", "No"],
    ["Sunny", "Warm", "High",   "Strong", "Cool", "Change", "Yes"],
], columns=["Sky", "AirTemp", "Humidity", "Wind", "Water", "Forecast", "EnjoySport"])

print("Training data:")
print(data, "\n")

attributes = data.iloc[:, :-1].values
target = data.iloc[:, -1].values

hypothesis = ["0"] * attributes.shape[1]

for i, row in enumerate(attributes):
    if target[i] == "Yes":
        for j, value in enumerate(row):
            if hypothesis[j] == "0":
                hypothesis[j] = value
            elif hypothesis[j] != value:
                hypothesis[j] = "?"
    print(f"After example {i + 1}: {hypothesis}")

print("\nMost specific hypothesis found by Find-S:")
print(hypothesis)
```

**4. Output:**

```text
Training data:
     Sky AirTemp Humidity    Wind Water Forecast EnjoySport
0  Sunny    Warm   Normal  Strong  Warm     Same        Yes
1  Sunny    Warm     High  Strong  Warm     Same        Yes
2  Rainy    Cold     High  Strong  Warm   Change         No
3  Sunny    Warm     High  Strong  Cool   Change        Yes 

After example 1: ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']
After example 2: ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
After example 3: ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
After example 4: ['Sunny', 'Warm', '?', 'Strong', '?', '?']

Most specific hypothesis found by Find-S:
['Sunny', 'Warm', '?', 'Strong', '?', '?']
```

---

### Practical 12

**1. Aim:** Implementation of Candidate elimination Algorithm

**2. Concept:** The Candidate Elimination algorithm maintains the full version space, bounded by the most specific hypothesis S and the most general hypotheses G. A positive example generalises S and removes inconsistent members of G, while a negative example specialises G. After all the examples, every hypothesis between S and G is consistent with the data. The classic EnjoySport dataset is used.

**3. Program:**

```python
import pandas as pd

data = pd.DataFrame([
    ["Sunny", "Warm", "Normal", "Strong", "Warm", "Same", "Yes"],
    ["Sunny", "Warm", "High",   "Strong", "Warm", "Same", "Yes"],
    ["Rainy", "Cold", "High",   "Strong", "Warm", "Change", "No"],
    ["Sunny", "Warm", "High",   "Strong", "Cool", "Change", "Yes"],
], columns=["Sky", "AirTemp", "Humidity", "Wind", "Water", "Forecast", "EnjoySport"])

concepts = data.iloc[:, :-1].values
target = data.iloc[:, -1].values
n = concepts.shape[1]

specific = list(concepts[0])
general = [["?"] * n for _ in range(n)]

def show_general(g):
    useful = [h for h in g if h != ["?"] * n]
    return useful if useful else [["?"] * n]

print("Initial S:", specific)
print("Initial G:", show_general(general), "\n")

for i, example in enumerate(concepts):
    if target[i] == "Yes":
        for j in range(n):
            if example[j] != specific[j]:
                specific[j] = "?"
                general[j][j] = "?"
    else:
        for j in range(n):
            if example[j] != specific[j]:
                general[j][j] = specific[j]
            else:
                general[j][j] = "?"
    print(f"After example {i + 1} ({target[i]}):")
    print("  S =", specific)
    print("  G =", show_general(general))

print("\nFinal Specific boundary S:", specific)
print("Final General boundary G :", show_general(general))
```

**4. Output:**

```text
Initial S: ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']
Initial G: [['?', '?', '?', '?', '?', '?']] 

After example 1 (Yes):
  S = ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']
  G = [['?', '?', '?', '?', '?', '?']]
After example 2 (Yes):
  S = ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
  G = [['?', '?', '?', '?', '?', '?']]
After example 3 (No):
  S = ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
  G = [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?'], ['?', '?', '?', '?', '?', 'Same']]
After example 4 (Yes):
  S = ['Sunny', 'Warm', '?', 'Strong', '?', '?']
  G = [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?']]

Final Specific boundary S: ['Sunny', 'Warm', '?', 'Strong', '?', '?']
Final General boundary G : [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?']]
```

---

### Practical 13

**1. Aim:** Write a program to implement simple Linear Regression and Plot the graph

**2. Concept:** Simple linear regression models one input variable x and one output y with the line y = mx + c. The least squares formulas give slope m = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - (sum(x))^2) and intercept c = (sum(y) - m*sum(x)) / n. The program computes them from scratch and plots the data points with the fitted line.

**3. Program:**

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
y = np.array([2.1, 4.3, 6.2, 8.1, 9.8, 12.2, 13.9, 16.1, 18.0, 20.2])

n = len(x)
slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x ** 2) - np.sum(x) ** 2)
intercept = (np.sum(y) - slope * np.sum(x)) / n

y_pred = slope * x + intercept
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"Slope (m)     : {slope:.4f}")
print(f"Intercept (c) : {intercept:.4f}")
print(f"Equation      : y = {slope:.4f}x + {intercept:.4f}")
print(f"R-squared     : {r2:.4f}")
print(f"Prediction for x = 12 : {slope * 12 + intercept:.4f}")

plt.figure(figsize=(7, 5))
plt.scatter(x, y, color="blue", label="Actual data")
plt.plot(x, y_pred, color="red", label="Regression line")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(True)
plt.savefig("linear_regression.png", dpi=100)
print("\nGraph saved as linear_regression.png")
```

**4. Output:**

```text
Slope (m)     : 1.9885
Intercept (c) : 0.1533
Equation      : y = 1.9885x + 0.1533
R-squared     : 0.9994
Prediction for x = 12 : 24.0152

Graph saved as linear_regression.png
```

**Graph generated:**

![linear_regression.png](linear_regression.png)

---

### Practical 14

**1. Aim:** Implement naive bayes theorem to classify the English text

**2. Concept:** Naive Bayes is a probabilistic classifier based on Bayes' theorem with the 'naive' assumption that features (words) are independent given the class. For text, sentences are converted into word-count vectors (bag of words), and the class with the highest posterior probability P(class | words) is chosen. Multinomial Naive Bayes is the usual choice for word counts. This program classifies movie review sentences as positive or negative.

**3. Program:**

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

texts = [
    "I love this movie it is wonderful and amazing",
    "What a great and fantastic film",
    "The acting was brilliant and the story was wonderful",
    "I really enjoyed this excellent movie",
    "A beautiful and delightful experience, I love it",
    "This is the best film, great story and brilliant acting",
    "An amazing movie with a fantastic and beautiful story",
    "Excellent acting and a wonderful film, I enjoyed it",
    "A great experience, I love this brilliant movie",
    "Fantastic story and amazing acting, the best movie",
    "I hate this movie it is terrible and boring",
    "What an awful and dull film",
    "The acting was bad and the story was boring",
    "I really disliked this horrible movie",
    "A miserable and disappointing experience, I hate it",
    "This is the worst film, bad story and terrible acting",
    "A boring movie with a dull and awful story",
    "Horrible acting and a terrible film, I disliked it",
    "A bad experience, I hate this boring movie",
    "Dull story and awful acting, the worst movie",
]
labels = ["positive"] * 10 + ["negative"] * 10

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=1, stratify=labels
)

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Training sentences:", len(X_train))
print("Testing sentences :", len(X_test))
print("Vocabulary size   :", len(vectorizer.vocabulary_))
print("Test accuracy     :", accuracy_score(y_test, model.predict(X_test_vec)))

new_texts = [
    "an amazing and wonderful story",
    "a terrible and boring movie",
    "I enjoyed the brilliant acting",
    "the worst and most awful film",
]
predictions = model.predict(vectorizer.transform(new_texts))
probabilities = model.predict_proba(vectorizer.transform(new_texts))

print("\nPredictions on new text:")
for text, pred, prob in zip(new_texts, predictions, probabilities):
    print(f'"{text}" -> {pred}  (probability = {max(prob):.3f})')
```

**4. Output:**

```text
Training sentences: 15
Testing sentences : 5
Vocabulary size   : 35
Test accuracy     : 0.8

Predictions on new text:
"an amazing and wonderful story" -> positive  (probability = 0.768)
"a terrible and boring movie" -> negative  (probability = 0.930)
"I enjoyed the brilliant acting" -> positive  (probability = 0.891)
"the worst and most awful film" -> negative  (probability = 0.891)
```

---

### Practical 15

**1. Aim:** Implement an algorithm to demonstrate the significance of genetic algorithm

**2. Concept:** A Genetic Algorithm (GA) is a search and optimisation technique inspired by natural selection. A population of candidate solutions (chromosomes) evolves over generations using selection (fitter individuals are chosen more often), crossover (combining two parents) and mutation (random bit flips). The program maximises f(x) = x^2 for x between 0 and 31 using 5-bit chromosomes, and shows the fitness improving from generation to generation.

**3. Program:**

```python
import random

random.seed(42)

BITS = 5
POP_SIZE = 6
GENERATIONS = 10
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.05

def decode(chromosome):
    return int("".join(map(str, chromosome)), 2)

def fitness(chromosome):
    x = decode(chromosome)
    return x * x

def select(population):
    total = sum(fitness(c) for c in population)
    pick = random.uniform(0, total)
    running = 0
    for c in population:
        running += fitness(c)
        if running >= pick:
            return c
    return population[-1]

def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, BITS - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]

def mutate(chromosome):
    return [1 - g if random.random() < MUTATION_RATE else g for g in chromosome]

population = [[random.randint(0, 1) for _ in range(BITS)] for _ in range(POP_SIZE)]
print("Maximise f(x) = x^2 for x in [0, 31]\n")

for gen in range(GENERATIONS + 1):
    best = max(population, key=fitness)
    avg = sum(fitness(c) for c in population) / POP_SIZE
    print(f"Generation {gen:2d}: best x = {decode(best):2d}, best fitness = {fitness(best):3d}, average fitness = {avg:6.1f}")
    new_population = [best]
    while len(new_population) < POP_SIZE:
        c1, c2 = crossover(select(population), select(population))
        new_population.append(mutate(c1))
        if len(new_population) < POP_SIZE:
            new_population.append(mutate(c2))
    population = new_population

best = max(population, key=fitness)
print("\nBest solution found: x =", decode(best), "f(x) =", fitness(best))
```

**4. Output:**

```text
Maximise f(x) = x^2 for x in [0, 31]

Generation  0: best x = 11, best fitness = 121, average fitness =   34.3
Generation  1: best x = 12, best fitness = 144, average fitness =   95.3
Generation  2: best x = 15, best fitness = 225, average fitness =  103.2
Generation  3: best x = 16, best fitness = 256, average fitness =  194.0
Generation  4: best x = 16, best fitness = 256, average fitness =  203.3
Generation  5: best x = 19, best fitness = 361, average fitness =  257.2
Generation  6: best x = 19, best fitness = 361, average fitness =  297.2
Generation  7: best x = 19, best fitness = 361, average fitness =  244.5
Generation  8: best x = 24, best fitness = 576, average fitness =  349.8
Generation  9: best x = 25, best fitness = 625, average fitness =  441.0
Generation 10: best x = 25, best fitness = 625, average fitness =  352.5

Best solution found: x = 25 f(x) = 625
```

---

### Practical 16

**1. Aim:** Implement the finite words classification system using Back-propagation algorithm.

**2. Concept:** Back-propagation trains a multi-layer neural network by passing inputs forward to get a prediction, measuring the error with a loss function, and propagating the error backwards using the chain rule so that every weight can be updated by gradient descent. Here a network with one hidden layer (sigmoid) and a softmax output classifies a finite vocabulary of 24 words into animal, fruit or color. Each word is converted into a 26-value letter-frequency vector. Only NumPy is used.

**3. Program:**

```python
import numpy as np

words = {
    "animal": ["cat", "dog", "lion", "tiger", "horse", "zebra", "camel", "rabbit"],
    "fruit":  ["apple", "mango", "grape", "banana", "orange", "lemon", "peach", "cherry"],
    "color":  ["red", "blue", "green", "yellow", "black", "white", "pink", "purple"],
}
classes = list(words.keys())

def encode(word):
    v = np.zeros(26)
    for ch in word:
        v[ord(ch) - ord("a")] += 1
    return v / len(word)

X, y = [], []
for idx, cls in enumerate(classes):
    for w in words[cls]:
        X.append(encode(w))
        y.append(idx)
X = np.array(X)
Y = np.eye(len(classes))[y]
all_words = [w for cls in classes for w in words[cls]]

np.random.seed(1)
n_in, n_hidden, n_out = 26, 12, len(classes)
W1 = np.random.randn(n_in, n_hidden) * 0.5
b1 = np.zeros(n_hidden)
W2 = np.random.randn(n_hidden, n_out) * 0.5
b2 = np.zeros(n_out)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

lr = 0.5
epochs = 3000

for epoch in range(epochs + 1):
    h = sigmoid(X @ W1 + b1)
    out = softmax(h @ W2 + b2)
    loss = -np.mean(np.sum(Y * np.log(out + 1e-9), axis=1))

    d_out = (out - Y) / len(X)
    dW2 = h.T @ d_out
    db2 = d_out.sum(axis=0)
    d_h = (d_out @ W2.T) * h * (1 - h)
    dW1 = X.T @ d_h
    db1 = d_h.sum(axis=0)

    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

    if epoch % 500 == 0:
        acc = np.mean(out.argmax(axis=1) == np.array(y))
        print(f"Epoch {epoch:4d}  loss = {loss:.4f}  accuracy = {acc * 100:.1f}%")

def predict(word):
    h = sigmoid(encode(word).reshape(1, -1) @ W1 + b1)
    out = softmax(h @ W2 + b2)
    return classes[out.argmax()], out.max()

print("\nPredictions for training words:")
for w in ["tiger", "mango", "yellow", "rabbit", "cherry", "purple"]:
    label, conf = predict(w)
    print(f"{w:8s} -> {label:7s} (confidence {conf:.3f})")

final = np.mean(softmax(sigmoid(X @ W1 + b1) @ W2 + b2).argmax(axis=1) == np.array(y))
print(f"\nFinal accuracy on all {len(all_words)} words: {final * 100:.1f}%")
```

**4. Output:**

```text
Epoch    0  loss = 1.1332  accuracy = 33.3%
Epoch  500  loss = 0.3065  accuracy = 95.8%
Epoch 1000  loss = 0.0958  accuracy = 100.0%
Epoch 1500  loss = 0.0451  accuracy = 100.0%
Epoch 2000  loss = 0.0270  accuracy = 100.0%
Epoch 2500  loss = 0.0186  accuracy = 100.0%
Epoch 3000  loss = 0.0138  accuracy = 100.0%

Predictions for training words:
tiger    -> animal  (confidence 0.984)
mango    -> fruit   (confidence 0.998)
yellow   -> color   (confidence 0.996)
rabbit   -> animal  (confidence 0.999)
cherry   -> fruit   (confidence 0.970)
purple   -> color   (confidence 0.978)

Final accuracy on all 24 words: 100.0%
```

---
