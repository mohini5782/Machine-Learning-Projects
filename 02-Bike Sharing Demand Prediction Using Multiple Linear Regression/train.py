# Check the daily rental counts
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

Path('results').mkdir(exist_ok=True)
df = pd.read_csv('data/day.csv')
df['dteday'] = pd.to_datetime(df.dteday, format='%d-%m-%Y')
assert df.dteday.is_unique and df.notna().all().all()
assert df.casual.add(df.registered).equals(df.cnt)
print(df.shape, df.dteday.min(), df.dteday.max())
print(df.groupby(df.dteday.dt.year).cnt.mean().round(1))

# Encode calendar and weather categories using the original reference levels
x = df.drop(columns=['dteday','instant','atemp','casual','registered','cnt']).copy()
categories = {'season':(1,'spring summer fall winter'),
              'weekday':(0,'sunday monday tuesday wednesday thursday friday saturday'),
              'mnth':(1,'jan feb march april may june july aug sep oct nov dec'),
              'weathersit':(1,'clear mist light heavy')}
for key,(start,labels) in categories.items():
    x[key] = x[key].map(dict(enumerate(labels.split(),start)))
train,test = train_test_split(x, train_size=.7, random_state=100)
for key in categories:
    levels = sorted(train[key].unique())
    assert test[key].isin(levels).all()
    for part in (train,test):
        part[key] = pd.Categorical(part[key], categories=levels)
def encode(part):
    return pd.get_dummies(part,columns=['mnth','season','weekday','weathersit'],drop_first=True,dtype=float)
a,b = encode(train),encode(test)
y,z = df.loc[a.index,'cnt'], df.loc[b.index,'cnt']
cols = ['temp','hum','windspeed']
scaler = MinMaxScaler()
a[cols] = scaler.fit_transform(a[cols])
b[cols] = scaler.transform(b[cols])
print('Training days',len(a),'Test days',len(b))

# Reproduce the RFE shortlist and original manual exclusions
selector = RFE(LinearRegression(), n_features_to_select=15).fit(a,y)
shortlist = a.columns[selector.support_]
print('RFE shortlist',list(shortlist))
features = shortlist.drop(['hum','mnth_nov','mnth_dec','mnth_jan','mnth_july'])
model = LinearRegression().fit(a[features],y)
coef = pd.Series(model.coef_,index=features,name='coefficient')
coef.to_csv('results/coefficients.csv',index_label='feature')
print(coef.round(1).to_string())

# Score held-out days in rental units
pred = model.predict(b[features])
scores = []
for label,values in [('Training mean',[y.mean()]*len(z)),('Linear regression',pred)]:
    scores.append([label,r2_score(z,values),mean_absolute_error(z,values),mean_squared_error(z,values)**.5])
metrics = pd.DataFrame(scores,columns=['Model','R2','MAE','RMSE'])
metrics.to_csv('results/metrics.csv',index=False)
print(metrics.round(4).to_string(index=False))

# Inspect errors and demand patterns
fig,ax = plt.subplots(1,2,figsize=(10,4))
monthly = df.groupby(['mnth','yr']).cnt.mean()
for year,color in [(0,'#116478'),(1,'#b54d29')]:
    line=monthly.xs(year,level=1)
    ax[0].plot(line.index,line,marker='o',color=color,label=str(2018+year))
ax[0].set(xticks=range(1,13),xlabel='Month',ylabel='Average daily rentals',title='Rental demand by month')
ax[0].legend(frameon=False)
ax[1].scatter(z,pred,color='#116478',alpha=.6,s=18)
ax[1].plot([0,9000],[0,9000],ls='--',color='#b54d29')
ax[1].set(xlabel='Actual rentals',ylabel='Estimated rentals',title='Held-out days')
for panel in ax:
    panel.spines[['top','right']].set_visible(False)
    panel.grid(alpha=.15)
fig.tight_layout()
fig.savefig('results/demand.png',dpi=150)
plt.show()
