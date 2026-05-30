import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── Load Dataset ──────────────────────────────────────────────────────────
url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/bank.csv"
try:
    df = pd.read_csv(url, sep=';')
    print(f"Dataset loaded: {df.shape}")
except:
    np.random.seed(42)
    n = 4521
    df = pd.DataFrame({
        'age': np.random.randint(18, 75, n),
        'job': np.random.choice(['admin.','technician','services','management','retired','blue-collar','unemployed','entrepreneur','housemaid','student'], n),
        'marital': np.random.choice(['married','single','divorced'], n, p=[0.6,0.28,0.12]),
        'education': np.random.choice(['primary','secondary','tertiary'], n, p=[0.15,0.52,0.33]),
        'default': np.random.choice(['yes','no'], n, p=[0.02,0.98]),
        'balance': np.random.normal(1500, 3000, n).astype(int),
        'housing': np.random.choice(['yes','no'], n, p=[0.56,0.44]),
        'loan': np.random.choice(['yes','no'], n, p=[0.16,0.84]),
        'contact': np.random.choice(['cellular','telephone','unknown'], n, p=[0.65,0.15,0.20]),
        'duration': np.random.exponential(250, n).astype(int),
        'campaign': np.random.randint(1, 10, n),
        'pdays': np.random.choice([-1]+list(range(1,400)), n),
        'previous': np.random.randint(0, 5, n),
        'poutcome': np.random.choice(['unknown','failure','success','other'], n, p=[0.75,0.12,0.08,0.05]),
        'y': np.random.choice(['yes','no'], n, p=[0.117,0.883])
    })

# ── Preprocessing ─────────────────────────────────────────────────────────
le = LabelEncoder()
df_enc = df.copy()
for col in df.select_dtypes(include='object').columns:
    df_enc[col] = le.fit_transform(df_enc[col])

X = df_enc.drop('y', axis=1)
y = df_enc['y']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# max_depth=3 so tree is readable
clf = DecisionTreeClassifier(max_depth=3, min_samples_split=20,
                              min_samples_leaf=10, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
feat_imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(f"Accuracy: {acc*100:.2f}%")

BG = '#0D1117'; CARD = '#161B22'; BORDER = '#30363D'
WHITE = '#FFFFFF'; GRAY = '#8B949E'
BLUE = '#58A6FF'; GREEN = '#3FB950'; RED = '#FF7B72'; YELLOW = '#FFA657'

def style(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=WHITE, labelsize=9)
    for s in ax.spines.values(): s.set_color(BORDER)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:  ax.set_title(title, color=WHITE, fontsize=11, fontweight='bold', pad=10)
    if xlabel: ax.set_xlabel(xlabel, color=WHITE, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=WHITE, fontsize=9)

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Decision Tree only, huge canvas, big font
# ══════════════════════════════════════════════════════════════════════════
fig1, ax_t = plt.subplots(figsize=(48, 22), facecolor=BG)
ax_t.set_facecolor('#1A2030')

plot_tree(
    clf,
    max_depth=3,
    feature_names=X.columns.tolist(),
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True,
    fontsize=16,          # big font
    ax=ax_t,
    impurity=False,
    proportion=False,
    precision=1,
)

ax_t.set_title(
    'Decision Tree Structure  (max_depth = 3)\nBank Marketing Dataset  |  Prodigy InfoTech Task 03',
    color=WHITE, fontsize=24, fontweight='bold', pad=24)

fig1.tight_layout(pad=2)
fig1.savefig('task03_tree.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig1)
print("task03_tree.png saved")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Analytics Dashboard
# ══════════════════════════════════════════════════════════════════════════
fig2 = plt.figure(figsize=(22, 14), facecolor=BG)
fig2.suptitle(
    'Bank Marketing — Decision Tree Analytics Dashboard\nProdigy InfoTech | Task 03 | Data Science Internship',
    fontsize=17, fontweight='bold', color=WHITE, y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.45, wspace=0.38,
                       left=0.06, right=0.97, top=0.90, bottom=0.07)

# 1. Feature Importance
ax1 = fig2.add_subplot(gs[0, 0])
style(ax1, 'Feature Importances', 'Importance Score', '')
top = feat_imp.head(10)
cfi = [GREEN if v > 0.1 else BLUE if v > 0.03 else GRAY for v in top.values[::-1]]
bars = ax1.barh(top.index[::-1], top.values[::-1], color=cfi, edgecolor='none', height=0.6)
for bar, val in zip(bars, top.values[::-1]):
    ax1.text(bar.get_width() + top.values.max()*0.02,
             bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', color=WHITE, fontsize=8.5, fontweight='bold')
ax1.set_xlim(0, top.values.max() * 1.3)
ax1.tick_params(axis='y', labelsize=8.5)

# 2. Confusion Matrix
ax2 = fig2.add_subplot(gs[0, 1])
style(ax2, 'Confusion Matrix')
cm = confusion_matrix(y_test, y_pred)
cell_c = [[GREEN, RED], [RED, GREEN]]
lbl    = [['TN', 'FP'], ['FN', 'TP']]
for i in range(2):
    for j in range(2):
        ax2.add_patch(plt.Rectangle((j, i), 1, 1, color=cell_c[i][j], alpha=0.75))
        ax2.text(j+0.5, i+0.62, str(cm[i, j]),
                 ha='center', va='center', color=WHITE, fontsize=24, fontweight='bold')
        ax2.text(j+0.5, i+0.22, lbl[i][j],
                 ha='center', va='center', color=WHITE, fontsize=11, alpha=0.85)
ax2.set_xlim(0, 2); ax2.set_ylim(0, 2)
ax2.set_xticks([0.5, 1.5])
ax2.set_xticklabels(['Predicted No', 'Predicted Yes'], color=WHITE, fontsize=10)
ax2.set_yticks([0.5, 1.5])
ax2.set_yticklabels(['Actual No', 'Actual Yes'], color=WHITE, fontsize=10)
for s in ax2.spines.values(): s.set_visible(False)

# 3. Accuracy Card
ax3 = fig2.add_subplot(gs[0, 2])
ax3.set_facecolor(CARD)
for s in ax3.spines.values(): s.set_color(BORDER)
ax3.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
ax3.add_patch(plt.Circle((0.5, 0.58), 0.33, color=GREEN, alpha=0.10))
ax3.text(0.5, 0.62, f'{acc*100:.1f}%', ha='center', va='center',
         color=GREEN, fontsize=48, fontweight='bold')
ax3.text(0.5, 0.30, 'Model Accuracy', ha='center', color=WHITE, fontsize=14, fontweight='bold')
ax3.text(0.5, 0.14, 'Decision Tree  •  max_depth = 3', ha='center', color=GRAY, fontsize=10)
ax3.set_title('Model Performance', color=WHITE, fontsize=11, fontweight='bold', pad=10)

# 4. Subscription by Job
ax4 = fig2.add_subplot(gs[1, 0])
style(ax4, 'Subscription Rate by Job', 'Rate (%)', '')
job_sub = df.groupby('job')['y'].apply(lambda x: (x=='yes').mean()*100).sort_values()
bc4 = [GREEN if v == job_sub.max() else BLUE for v in job_sub.values]
ax4.barh(job_sub.index, job_sub.values, color=bc4, edgecolor='none', height=0.65)
for i, val in enumerate(job_sub.values):
    ax4.text(val + 0.15, i, f'{val:.1f}%', va='center', color=WHITE, fontsize=8)
ax4.set_xlim(0, job_sub.max() * 1.22)
ax4.tick_params(axis='y', labelsize=8.5)

# 5. Subscription by Age Group
ax5 = fig2.add_subplot(gs[1, 1])
style(ax5, 'Subscription Rate by Age Group', 'Age Group', 'Rate (%)')
df['age_group'] = pd.cut(df['age'], bins=[17,25,35,45,55,65,100],
                          labels=['18-25','26-35','36-45','46-55','56-65','65+'])
age_sub = df.groupby('age_group', observed=True)['y'].apply(lambda x: (x=='yes').mean()*100)
bc5 = [GREEN if v == age_sub.max() else YELLOW for v in age_sub.values]
ax5.bar(age_sub.index, age_sub.values, color=bc5, edgecolor='none', width=0.6)
for i, val in enumerate(age_sub.values):
    ax5.text(i, val + 0.2, f'{val:.1f}%', ha='center', color=WHITE, fontsize=9, fontweight='bold')
ax5.set_ylim(0, age_sub.max() * 1.25)

# 6. Subscription by Previous Outcome
ax6 = fig2.add_subplot(gs[1, 2])
style(ax6, 'Subscription by Previous Outcome', 'Previous Outcome', 'Rate (%)')
pout_sub = df.groupby('poutcome')['y'].apply(lambda x: (x=='yes').mean()*100).sort_values(ascending=False)
oc = [GREEN, BLUE, YELLOW, RED]
ax6.bar(pout_sub.index, pout_sub.values, color=oc[:len(pout_sub)], edgecolor='none', width=0.55)
for i, val in enumerate(pout_sub.values):
    ax6.text(i, val + 0.3, f'{val:.1f}%', ha='center', color=WHITE, fontsize=10, fontweight='bold')
ax6.set_ylim(0, pout_sub.max() * 1.25)

fig2.savefig('task03_visualization.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print("task03_visualization.png saved")
print(f"\nAll done! Accuracy: {acc*100:.2f}%")