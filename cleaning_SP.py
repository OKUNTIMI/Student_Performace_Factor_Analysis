import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df =pd.read_csv('Student_Performance.csv')

#print(df.isnull().sum())
df.dropna()
#print(df.duplicated().sum())
df=df.drop_duplicates()

#print(df['travel_time'].unique())
label_map={'<15 min':'near','15-30 min':'moderate','30-60 min':'far','>60 min':'very far'}
df['distance']=df['travel_time'].map(label_map)
#print(df['distance'].unique())
#print(df['distance'].value_counts())

#sns.histplot(df['overall_score'], kde=True)
#plt.show()
#print(df['overall_score'].skew())

round_up=['math_score','science_score','english_score','overall_score']
df[round_up]=df[round_up].round().astype(int)

#print(df['final_grade'].unique())
#df['final_grade']= df['final_grade'].str.upper()
bins=[-1,49,59,69,79,89,100]
labels=['F','E','D','C','B','A']
df['final_grade']=pd.cut(df['overall_score'], bins=bins, labels=labels)
df['final_grade']=df['final_grade'].astype(str)
#sns.histplot(df['final_grade'], kde=True)

failing_grades=['F','E','D']
df['pass_fail']=df['final_grade'].apply(lambda x: 'fail' if x in failing_grades else 'pass')
#print(df['pass_fail'].value_counts())


df.info()

df.to_csv('Cleaned_Student_Performance.csv', index=False)






