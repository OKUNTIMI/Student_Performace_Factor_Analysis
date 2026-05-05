import pandas as pd
df =pd.read_csv('Student_Performance.csv')
df=df.drop_duplicates()
label_map={'<15 min':'near','15-30 min':'moderate','30-60 min':'far','>60 min':'very far'}
df['distance']=df['travel_time'].map(label_map)
failing_grades=['f','e','d']
df['pass_fail']=df['final_grade'].apply(lambda x: 'fail' if x in failing_grades else 'pass')
#print(df.info())


df.to_csv('Partial_Cleaning.csv', index=False)