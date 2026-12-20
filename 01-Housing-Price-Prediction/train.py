# Load the housing records
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

Path('results').mkdir(exist_ok=True)
df = pd.read_csv('data/Housing.csv')
print('Rows and columns', df.shape, 'Missing cells', df.isna().sum().sum())
assert df.notna().all().all()

# Use one split and learn transformations on training rows
X, y = df.drop(columns='price'), df.price
train, test, y_train, y_test = train_test_split(X, y, test_size=.30, random_state=100)
numeric = X.select_dtypes('number').columns.tolist()
categories = X.select_dtypes('object').columns.tolist()
prep = ColumnTransformer([
    ('numeric', MinMaxScaler(), numeric),
    ('category', OneHotEncoder(drop='first', sparse_output=False), categories)
], verbose_feature_names_out=False)
a = prep.fit_transform(train)
b = prep.transform(test)
names = prep.get_feature_names_out()
print(len(train), 'training rows;', len(test), 'test rows;', len(names), 'encoded features')

# Compare three specifications on the same held-out homes
masks = {'Area only': names == 'area', 'All features': names != 'price',
         'RFE (10)': RFE(LinearRegression(), n_features_to_select=10).fit(a,y_train).support_}
rows = []
predictions = {}
for label, mask in masks.items():
    model = LinearRegression().fit(a[:, mask], y_train)
    pred = model.predict(b[:, mask])
    predictions[label] = pred
    rows.append([label, mask.sum(), r2_score(y_test,pred),
                 mean_absolute_error(y_test,pred), mean_squared_error(y_test,pred)**.5])
metrics = pd.DataFrame(rows, columns=['Model','Features','R2','MAE','RMSE'])
metrics.to_csv('results/metrics.csv', index=False)
print(metrics.round(3).to_string(index=False))
selected = pd.DataFrame({'feature': names, 'selected': masks['RFE (10)']})
selected.to_csv('results/selection.csv', index=False)
print('Selected:', ', '.join(names[masks['RFE (10)']]))

# Inspect the errors of the reduced model
p = predictions['RFE (10)']/1e6
actual = y_test/1e6
fig, axes = plt.subplots(1,2,figsize=(10,4))
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.15)
axes[0].scatter(actual,p,color='#126579',alpha=.7,s=20)
lo, hi = min(actual.min(),p.min()), max(actual.max(),p.max())
axes[0].plot([lo,hi],[lo,hi],'--',color='#b74425')
axes[0].set(title='Actual vs predicted price',xlabel='Actual (millions)',ylabel='Predicted (millions)')
axes[1].scatter(p,actual-p,color='#126579',alpha=.7,s=20)
axes[1].axhline(0,ls='--',color='#b74425')
axes[1].set(title='Where the model misses',xlabel='Predicted (millions)',ylabel='Actual minus predicted (millions)')
fig.tight_layout()
fig.savefig('results/diagnostics.png',dpi=150)
plt.show()
