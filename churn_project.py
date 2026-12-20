"""
Customer Churn Prediction - E-Commerce
Student: Hassna Stin

Run:   pip install pandas numpy scipy matplotlib scikit-learn xgboost imbalanced-learn openpyxl
       python churn_project.py "E Commerce Dataset.xlsx"      (or a CSV copy of the dataset)
Outputs (figures + risk scores) are written to ./churn_outputs/
Total run time: about 5-10 minutes on a laptop.
"""
import sys, matplotlib
matplotlib.use('Agg')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, RandomizedSearchCV
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, precision_score, recall_score, f1_score)
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, DMatrix
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC

SEED = 7
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.width', 140, 'display.max_columns', 40)
OUT = Path('churn_outputs'); OUT.mkdir(exist_ok=True)
pd.set_option('display.max_rows', 60)
def save(name):
    plt.savefig(OUT / name, dpi=150, bbox_inches='tight'); plt.close('all'); print(f'  [figure saved] {name}')
def banner(t):
    print('\n' + '=' * 70 + f'\n{t}\n' + '=' * 70)
def display(x):
    print(x)


banner('LOADING DATA')
# Load the data — works with the original Kaggle Excel file or a CSV export of it
candidates = ['E Commerce Dataset.xlsx', 'ecommerce_churn.csv', 'E Commerce Dataset.csv']
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else next(p for p in candidates if Path(p).exists())
raw = (pd.read_excel(DATA_PATH, sheet_name='E Comm') if DATA_PATH.endswith('.xlsx')
       else pd.read_csv(DATA_PATH))
raw = raw.rename(columns={'DaySinceLastOrder': 'DaysSinceLastOrder'})  # Kaggle typo
print(DATA_PATH, raw.shape)
print(f"Churn rate: {raw.Churn.mean():.1%}")
print(raw.head())

banner('PHASE 1 - DATA EXPLORATION & CLEANING')
audit = pd.DataFrame({'dtype': raw.dtypes.astype(str),
                      'missing': raw.isna().sum(),
                      'missing_%': (raw.isna().mean()*100).round(1),
                      'unique': raw.nunique()})
print(audit[audit.missing > 0].sort_values('missing', ascending=False))

num_missing = raw.columns[raw.isna().any()].tolist()
print("Missing values per row:", raw[num_missing].isna().sum(axis=1).value_counts().to_dict())

rows = []
for c in num_missing:
    m = raw[c].isna()
    chi2, p, *_ = chi2_contingency(pd.crosstab(m, raw.Churn))
    rows.append({'column': c, 'churn_if_missing': raw.loc[m, 'Churn'].mean(),
                 'churn_if_present': raw.loc[~m, 'Churn'].mean(), 'p_value': p})
miss_tbl = pd.DataFrame(rows).set_index('column').sort_values('churn_if_missing', ascending=False)
print(miss_tbl.round(4))

ax = miss_tbl[['churn_if_missing', 'churn_if_present']].plot.barh(figsize=(7, 3.6), color=['#d1495b', '#9aa5b1'])
ax.axvline(raw.Churn.mean(), ls='--', c='k', lw=1); ax.set_xlabel('Churn rate')
ax.set_title('Churn rate when a value is missing vs present'); plt.tight_layout(); save('01_missingness_vs_churn.png')

for c in ['PreferredLoginDevice', 'PreferredPaymentMode', 'PreferedOrderCat']:
    print(c, raw[c].value_counts().to_dict())

cols = ['WarehouseToHome', 'Tenure', 'DaysSinceLastOrder', 'CouponUsed', 'OrderCount', 'CashbackAmount']
out = []
for c in cols:
    s = raw[c].dropna(); q1, q3 = s.quantile([.25, .75]); hi = q3 + 1.5*(q3 - q1)
    out.append({'column': c, 'IQR_upper_fence': hi, 'n_flagged_by_IQR': int((s > hi).sum()),
                'top_5_values': sorted(s)[-5:]})
print(pd.DataFrame(out).set_index('column'))

fig, axes = plt.subplots(1, len(cols), figsize=(13, 3))
for ax, c in zip(axes, cols):
    ax.boxplot(raw[c].dropna(), vert=True, widths=.6); ax.set_title(c, fontsize=8); ax.set_xticks([])
plt.suptitle('Raw distributions', y=1.03); plt.tight_layout(); save('02_raw_distributions.png')

feat_cols = [c for c in raw.columns if c != 'CustomerID']
n_dup = raw.duplicated(subset=feat_cols).sum()
print(f"Rows identical to another row in every column except CustomerID: {n_dup}")

# How many test rows would have an identical twin in the training set if we did NOT de-duplicate?
tr, te = train_test_split(raw, test_size=.2, stratify=raw.Churn, random_state=SEED)
twins = te.merge(tr[feat_cols].drop_duplicates(), on=feat_cols, how='inner')
print(f"Test rows with an exact copy in train (no de-duplication): {len(twins)} of {len(te)}  ({len(twins)/len(te):.1%})")

def clean(raw):
    df = raw.copy()
    df['PreferredLoginDevice'] = df['PreferredLoginDevice'].replace({'Phone': 'Mobile Phone'})
    df['PreferredPaymentMode'] = df['PreferredPaymentMode'].replace({'CC': 'Credit Card', 'COD': 'Cash on Delivery'})
    df['PreferedOrderCat'] = df['PreferedOrderCat'].replace({'Mobile': 'Mobile Phone'})
    df.loc[df['WarehouseToHome'] > 100, 'WarehouseToHome'] -= 100      # 126/127 -> 26/27
    return df.drop_duplicates(subset=[c for c in df.columns if c != 'CustomerID']).reset_index(drop=True)

df = clean(raw)
FEATURES = [c for c in df.columns if c not in ('CustomerID', 'Churn')]
X, y = df[FEATURES], df['Churn']
X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, df['CustomerID'], test_size=0.2, stratify=y, random_state=SEED)
print(f"After cleaning: {df.shape[0]} customers | train {len(X_train)} | test {len(X_test)} | churn rate {y.mean():.1%}")

banner('PHASE 2 - FEATURE ENGINEERING')
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor

NUM_MISSING = ['Tenure', 'WarehouseToHome', 'HourSpendOnApp', 'OrderAmountHikeFromlastYear',
               'CouponUsed', 'OrderCount', 'DaysSinceLastOrder']
NUM_COMPLETE = ['CityTier', 'NumberOfDeviceRegistered', 'SatisfactionScore', 'NumberOfAddress',
                'Complain', 'CashbackAmount']
CAT = ['PreferredLoginDevice', 'PreferredPaymentMode', 'Gender', 'PreferedOrderCat', 'MaritalStatus']

class ChurnFeatureBuilder(BaseEstimator, TransformerMixin):
    # Predictive imputation + missing flags + RFM + behavioural features + ordinal-encoded categoricals.
    def __init__(self, random_state=42):
        self.random_state = random_state

    def _numeric_block(self, X):
        codes = pd.DataFrame({c: X[c].map({v: i for i, v in enumerate(self.cat_levels_[c])}) for c in CAT},
                             index=X.index)
        return pd.concat([X[NUM_MISSING + NUM_COMPLETE], codes], axis=1)

    def fit(self, X, y=None):
        self.cat_levels_ = {c: sorted(X[c].dropna().unique()) for c in CAT}
        Xn = self._numeric_block(X)
        self.imputer_ = IterativeImputer(
            estimator=ExtraTreesRegressor(n_estimators=15, max_depth=8, min_samples_leaf=3,
                                          n_jobs=-1, random_state=self.random_state),
            max_iter=3, random_state=self.random_state).fit(Xn)
        imp = pd.DataFrame(self.imputer_.transform(Xn), columns=Xn.columns, index=X.index)
        q = [.2, .4, .6, .8]
        self.edges_ = {'R': np.unique(imp['DaysSinceLastOrder'].quantile(q)),
                       'F': np.unique(imp['OrderCount'].quantile(q)),
                       'M': np.unique(imp['CashbackAmount'].quantile(q))}
        return self

    def transform(self, X):
        flags = X[NUM_MISSING].isna().astype(int).add_suffix('_missing')
        Xn = self._numeric_block(X)
        f = pd.DataFrame(self.imputer_.transform(Xn), columns=Xn.columns, index=X.index)
        # keep imputed values within valid ranges
        for c in ['Tenure', 'HourSpendOnApp', 'CouponUsed', 'OrderCount', 'DaysSinceLastOrder']:
            f[c] = f[c].clip(lower=0).round()
        f['OrderCount'] = f['OrderCount'].clip(lower=1)
        f['CouponUsed'] = np.minimum(f['CouponUsed'], f['OrderCount'])
        for c in CAT:
            f[c] = Xn[c].fillna(-1).astype(int)          # unseen category -> -1
        # RFM scores (5 = best)
        f['R_score'] = 5 - np.digitize(f['DaysSinceLastOrder'], self.edges_['R'], right=True).clip(0, 4)
        f['F_score'] = 1 + np.digitize(f['OrderCount'], self.edges_['F'], right=True).clip(0, 4)
        f['M_score'] = 1 + np.digitize(f['CashbackAmount'], self.edges_['M'], right=True).clip(0, 4)
        f['RFM_total'] = f[['R_score', 'F_score', 'M_score']].sum(axis=1)
        # behavioural indicators
        f['coupon_rate'] = f['CouponUsed'] / f['OrderCount']
        f['cashback_per_order'] = f['CashbackAmount'] / f['OrderCount']
        f['address_churn_rate'] = f['NumberOfAddress'] / (f['Tenure'] + 1)
        f['new_customer'] = (f['Tenure'] <= 2).astype(int)
        f['complain_recent'] = f['Complain'] * (f['DaysSinceLastOrder'] <= 3).astype(int)
        f['unhappy_complainer'] = f['Complain'] * (f['SatisfactionScore'] <= 2).astype(int)
        f['orders_per_tenure_month'] = f['OrderCount'] / (f['Tenure'] + 1)
        f['app_hours_per_device'] = f['HourSpendOnApp'] / f['NumberOfDeviceRegistered']
        return pd.concat([f, flags], axis=1)

fb = ChurnFeatureBuilder().fit(X_train)
F_train = fb.transform(X_train)
print(F_train.shape[1], "model features")

tmp = F_train.assign(Churn=y_train.values)
fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
for ax, c in zip(axes, ['R_score', 'F_score', 'M_score', 'new_customer']):
    tmp.groupby(c).Churn.mean().plot.bar(ax=ax, color='#2e86ab'); ax.set_title(c); ax.set_xlabel('')
axes[0].set_ylabel('Churn rate'); plt.tight_layout(); save('03_rfm_churn_rates.png')
print(tmp.groupby('unhappy_complainer').Churn.mean().rename('churn rate by unhappy_complainer'))

spear = F_train.corrwith(y_train, method='spearman')
disc = [F_train.columns.get_loc(c) for c in F_train.columns if F_train[c].nunique() <= 10]
mi = pd.Series(mutual_info_classif(F_train, y_train, discrete_features=disc, random_state=SEED), index=F_train.columns)
rel = pd.DataFrame({'spearman': spear, '|spearman|': spear.abs(), 'mutual_info': mi})
rel['rank_avg'] = rel[['|spearman|', 'mutual_info']].rank(ascending=False).mean(axis=1)
rel = rel.sort_values('rank_avg')

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
top = rel.head(18)
top['spearman'][::-1].plot.barh(ax=axes[0], color=np.where(top['spearman'][::-1] > 0, '#d1495b', '#2e86ab'))
axes[0].set_title('Spearman ρ with churn (red = raises churn)')
top['mutual_info'][::-1].plot.barh(ax=axes[1], color='#6c757d'); axes[1].set_title('Mutual information')
plt.tight_layout(); save('04_feature_relevance.png')

# redundancy check: highly correlated feature pairs
corr = F_train.corr(method='spearman').abs()
pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().sort_values(ascending=False))
print("Most redundant pairs:\n", pairs.head(6).round(2))

banner('PHASE 3 - MODEL DEVELOPMENT & EVALUATION')
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
spw = (y_train == 0).sum() / (y_train == 1).sum()
binary_like = ['Complain', 'new_customer', 'complain_recent', 'unhappy_complainer']
cat_idx = [F_train.columns.get_loc(c) for c in F_train.columns
           if c in CAT or c in binary_like or c.endswith('_missing')]

def make_model(name, weighted):
    if name == 'RandomForest':
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED,
                                      class_weight='balanced_subsample' if weighted else None)
    return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=spw if weighted else 1,
                         eval_metric='aucpr', n_jobs=-1, random_state=SEED)

def make_pipe(name, strategy):
    steps = [('features', ChurnFeatureBuilder(random_state=SEED))]
    if strategy == 'SMOTENC':
        steps.append(('smote', SMOTENC(categorical_features=cat_idx, random_state=SEED)))
    steps.append(('model', make_model(name, strategy == 'class weights')))
    return Pipeline(steps)

results, oof = [], {}
for name in ['RandomForest', 'XGBoost']:
    for strategy in ['none', 'class weights', 'SMOTENC']:
        p = cross_val_predict(make_pipe(name, strategy), X_train, y_train, cv=cv, method='predict_proba')[:, 1]
        oof[(name, strategy)] = p
        results.append({'model': name, 'imbalance': strategy,
                        'PR_AUC': average_precision_score(y_train, p), 'ROC_AUC': roc_auc_score(y_train, p),
                        'recall@0.5': recall_score(y_train, p >= .5), 'precision@0.5': precision_score(y_train, p >= .5)})
res = pd.DataFrame(results).sort_values('PR_AUC', ascending=False)
print(res.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for (name, strategy), p in oof.items():
    pr, rc, _ = precision_recall_curve(y_train, p)
    ax.plot(rc, pr, lw=1.6 if name == 'XGBoost' else 1, ls='-' if name == 'XGBoost' else '--',
            label=f"{name} · {strategy} (AP={average_precision_score(y_train, p):.3f})")
ax.axhline(y_train.mean(), c='grey', lw=.8, ls=':', label='random baseline')
ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_title('Out-of-fold precision–recall curves')
ax.legend(fontsize=7, loc='lower left'); plt.tight_layout(); save('05_pr_curves.png')

print('\nTuning XGBoost (this step takes a few minutes)...')
search = RandomizedSearchCV(
    make_pipe('XGBoost', 'class weights'),
    param_distributions={'model__max_depth': [3, 4, 5, 6, 7],
                         'model__learning_rate': [0.03, 0.05, 0.08, 0.12],
                         'model__n_estimators': [300, 500, 700],
                         'model__min_child_weight': [1, 3, 5],
                         'model__subsample': [0.7, 0.85, 1.0],
                         'model__colsample_bytree': [0.6, 0.8, 1.0]},
    n_iter=12, scoring='average_precision', cv=cv, random_state=SEED, n_jobs=1, refit=False)
search.fit(X_train, y_train)
best_params = search.best_params_
print("Best CV PR-AUC:", round(search.best_score_, 4)); print(best_params)

CUSTOMER_VALUE = 150   # future margin from a customer who stays (USD)
OFFER_COST     = 12    # cost of a retention incentive per contacted customer (USD)
SAVE_RATE      = 0.30  # share of true churners who stay because of the offer

def campaign_profit(y_true, contact, value=CUSTOMER_VALUE, cost=OFFER_COST, save=SAVE_RATE):
    # Net profit vs doing nothing: saved churners' value minus all offer costs.
    y_true, contact = np.asarray(y_true), np.asarray(contact)
    return (contact & (y_true == 1)).sum() * save * value - contact.sum() * cost

final_pipe = make_pipe('XGBoost', 'class weights').set_params(**best_params)
oof_best = cross_val_predict(final_pipe, X_train, y_train, cv=cv, method='predict_proba')[:, 1]

thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
curve = pd.DataFrame({'threshold': thresholds,
                      'profit': [campaign_profit(y_train, oof_best >= t) for t in thresholds],
                      'precision': [precision_score(y_train, oof_best >= t, zero_division=0) for t in thresholds],
                      'recall': [recall_score(y_train, oof_best >= t) for t in thresholds]})
BEST_T = float(curve.loc[curve.profit.idxmax(), 'threshold'])

fig, ax1 = plt.subplots(figsize=(7.5, 4))
ax1.plot(curve.threshold, curve.profit, c='#2a9d8f', lw=2, label='campaign profit (train OOF)')
ax1.axvline(BEST_T, c='#2a9d8f', ls='--'); ax1.axvline(0.5, c='grey', ls=':')
ax1.set_xlabel('Decision threshold'); ax1.set_ylabel('Profit (USD, training customers)')
ax2 = ax1.twinx()
ax2.plot(curve.threshold, curve.precision, c='#e76f51', lw=1, label='precision')
ax2.plot(curve.threshold, curve.recall, c='#264653', lw=1, label='recall'); ax2.set_ylim(0, 1.05)
fig.legend(loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(.5, -0.02)); ax1.set_title(f'Profit-optimal threshold = {BEST_T}')
plt.tight_layout(rect=(0, .06, 1, 1)); save('06_profit_threshold.png')
print(curve.set_index('threshold').loc[[BEST_T, 0.5]].round(3))

final_pipe.fit(X_train, y_train)
p_test = final_pipe.predict_proba(X_test)[:, 1]

def summary(t):
    pred = p_test >= t
    return {'threshold': t, 'precision': precision_score(y_test, pred), 'recall': recall_score(y_test, pred),
            'F1': f1_score(y_test, pred), 'contacted': int(pred.sum()),
            'profit_USD': campaign_profit(y_test, pred)}
print(f"Test PR-AUC = {average_precision_score(y_test, p_test):.3f} | Test ROC-AUC = {roc_auc_score(y_test, p_test):.3f}")
test_tbl = pd.DataFrame([summary(BEST_T), summary(0.5)]).set_index('threshold')
print(test_tbl.round(3))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
for ax, t in zip(axes, [BEST_T, 0.5]):
    cm = confusion_matrix(y_test, p_test >= t)
    ax.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, v, ha='center', va='center', fontsize=12,
                                                 color='white' if v > cm.max()/2 else 'black')
    ax.set_xticks([0, 1], ['stay', 'churn']); ax.set_yticks([0, 1], ['stay', 'churn'])
    ax.set_xlabel('predicted'); ax.set_ylabel('actual'); ax.set_title(f'threshold {t}')
plt.tight_layout(); save('07_confusion_matrices.png')

# What does the final model actually rely on? (permutation importance on the TEST set, PR-AUC drop)
perm = permutation_importance(final_pipe, X_test, y_test, scoring='average_precision',
                              n_repeats=10, random_state=SEED, n_jobs=1)
pi = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
pi.tail(12).plot.barh(figsize=(6.5, 4), color='#2e86ab')
plt.title('Permutation importance (drop in test PR-AUC)\nraw input columns'); plt.tight_layout(); save('08_permutation_importance.png')

banner('PHASE 4 - BUSINESS DEPLOYMENT')
HIGH_CUT = 0.70
tiers = pd.cut(p_test, [-0.01, BEST_T, HIGH_CUT, 1.01], labels=['Low', 'Medium', 'High'], right=False)
scored = pd.DataFrame({'CustomerID': id_test.values, 'churn_prob': p_test, 'tier': tiers, 'actual_churn': y_test.values})
tier_tbl = scored.groupby('tier', observed=True).agg(customers=('CustomerID', 'size'),
                                                     avg_prob=('churn_prob', 'mean'),
                                                     actual_churn_rate=('actual_churn', 'mean'),
                                                     churners_captured=('actual_churn', 'sum'))
tier_tbl['share_of_all_churners'] = tier_tbl.churners_captured / scored.actual_churn.sum()
print(tier_tbl.round(3))

DRIVERS = {
    'Early-life / onboarding': ['Tenure', 'new_customer', 'Tenure_missing', 'orders_per_tenure_month', 'address_churn_rate'],
    'Service failure':         ['Complain', 'complain_recent', 'unhappy_complainer', 'SatisfactionScore'],
    'Weak rewards / price':    ['CashbackAmount', 'cashback_per_order', 'M_score', 'coupon_rate', 'CouponUsed',
                                'CouponUsed_missing', 'OrderAmountHikeFromlastYear', 'OrderAmountHikeFromlastYear_missing'],
    'Disengagement':           ['DaysSinceLastOrder', 'R_score', 'OrderCount', 'F_score', 'RFM_total', 'HourSpendOnApp',
                                'app_hours_per_device', 'DaysSinceLastOrder_missing', 'OrderCount_missing', 'HourSpendOnApp_missing'],
    'Delivery / logistics':    ['WarehouseToHome', 'WarehouseToHome_missing', 'CityTier', 'NumberOfAddress'],
}
ACTIONS = {
    'Early-life / onboarding': 'Onboarding journey: welcome voucher on 2nd order + guided app tour',
    'Service failure':         'Service recovery: personal call from support within 48h + goodwill credit',
    'Weak rewards / price':    'Boosted cashback tier for 3 months / personalised coupon',
    'Disengagement':           'Win-back push & email with category-based recommendations',
    'Delivery / logistics':    'Free express delivery for 60 days',
    'Profile / preferences':   'Loyalty programme invitation with category perks',
}
F_test = final_pipe.named_steps['features'].transform(X_test)
booster = final_pipe.named_steps['model'].get_booster()
contrib = pd.DataFrame(booster.predict(DMatrix(F_test), pred_contribs=True)[:, :-1], columns=F_test.columns, index=F_test.index)
mapped = {f for fs in DRIVERS.values() for f in fs}
DRIVERS['Profile / preferences'] = [c for c in F_test.columns if c not in mapped]
driver_scores = pd.DataFrame({d: contrib[fs].sum(axis=1) for d, fs in DRIVERS.items()})

scored['main_driver'] = driver_scores.idxmax(axis=1).values
scored['recommended_action'] = scored['main_driver'].map(ACTIONS)
scored.loc[scored.tier == 'Low', ['main_driver', 'recommended_action']] = ['—', 'No action (monitor)']

at_risk = scored[scored.tier != 'Low']
mix = pd.crosstab(at_risk.main_driver, at_risk.tier.astype(str))
print(mix.assign(total=mix.sum(axis=1)).sort_values('total', ascending=False))
print(scored.sort_values('churn_prob', ascending=False).head(10)[['CustomerID','churn_prob','tier','actual_churn','main_driver']].round(3).to_string(index=False))

# Global view of drivers (mean |SHAP| per driver group), useful for the stakeholder slide
glob = driver_scores.abs().mean().sort_values()
glob.plot.barh(figsize=(6, 3), color='#e76f51'); plt.title('What drives churn risk overall (mean |SHAP|)')
plt.tight_layout(); save('09_churn_drivers.png')

n = len(y_test); rng = np.random.default_rng(SEED)
model_contact = p_test >= BEST_T
strategies = {
    'Do nothing': np.zeros(n, bool),
    'Contact everyone': np.ones(n, bool),
    'Random (same volume as model)': rng.permutation(n) < model_contact.sum(),
    'Rule: complained customers only': X_test['Complain'].values == 1,
    'Model @ 0.5': p_test >= 0.5,
    f'Model @ profit threshold {BEST_T}': model_contact,
}
roi = pd.DataFrame({k: {'contacted': int(v.sum()),
                        'churners_reached': int((v & (y_test.values == 1)).sum()),
                        'campaign_cost': v.sum() * OFFER_COST,
                        'value_saved': (v & (y_test.values == 1)).sum() * SAVE_RATE * CUSTOMER_VALUE,
                        'net_profit': campaign_profit(y_test, v)} for k, v in strategies.items()}).T
roi['ROI'] = np.where(roi.campaign_cost > 0, roi.net_profit / roi.campaign_cost.replace(0, np.nan), np.nan)
print(roi.round(2))

# Scale to the full customer base (test set is 20% of customers)
best = roi.loc[f'Model @ profit threshold {BEST_T}']
scale = len(df) / n
print(f"Projected net profit per campaign on all {len(df):,} customers: ${best.net_profit*scale:,.0f} "
      f"(ROI {best.ROI:.0%}, contacting ~{best.contacted*scale:,.0f} customers)")

values, save_rates = [75, 100, 150, 200, 300], [0.10, 0.20, 0.30, 0.40, 0.50]
grid_t = pd.DataFrame(index=save_rates, columns=values, dtype=float)
grid_p = grid_t.copy()
for v in values:
    for s in save_rates:
        prof = [campaign_profit(y_train, oof_best >= t, value=v, save=s) for t in thresholds]
        t_star = thresholds[int(np.argmax(prof))]
        grid_t.loc[s, v] = t_star
        grid_p.loc[s, v] = campaign_profit(y_test, p_test >= t_star, value=v, save=s)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, g, title, fmt in [(axes[0], grid_t, 'Optimal threshold', '{:.2f}'), (axes[1], grid_p, 'Test-set net profit (USD)', '{:,.0f}')]:
    im = ax.imshow(g.values.astype(float), cmap='YlGn', aspect='auto')
    for (i, j), val in np.ndenumerate(g.values): ax.text(j, i, fmt.format(val), ha='center', va='center', fontsize=8)
    ax.set_xticks(range(len(values)), [f'${v}' for v in values]); ax.set_yticks(range(len(save_rates)), [f'{s:.0%}' for s in save_rates])
    ax.set_xlabel('Customer value'); ax.set_ylabel('Save rate'); ax.set_title(f'{title}  (offer cost ${OFFER_COST})')
plt.tight_layout(); save('10_sensitivity.png')
print('Test-set net profit by assumption (rows = save rate, cols = customer value):'); print(grid_p.round(0))

# Deliverable for the CRM team
scored.sort_values('churn_prob', ascending=False).to_csv(OUT / 'churn_risk_scores_test.csv', index=False)
print(f"\nDone. All figures and churn_risk_scores_test.csv saved in: {OUT.resolve()}")
