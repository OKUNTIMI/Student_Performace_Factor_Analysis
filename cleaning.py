import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('StudentPerformanceFactors.csv')

print(df.head())
print(df.shape)


df[['Distance_from_Home','Parental_Education_Level','Teacher_Quality']] = df[['Distance_from_Home','Parental_Education_Level','Teacher_Quality']].fillna('Unknown')


Q1 =df['Hours_Studied'].quantile(0.25)
Q3 = df['Hours_Studied'].quantile(0.75)
IQR = Q3-Q1

upper_limit = Q3 + 1.5 * IQR
df = df[df['Hours_Studied'] <= upper_limit]
print(f"values above {upper_limit } were removed")

sns.boxplot(x=df['Hours_Studied'])
plt.show()
print(df['Hours_Studied'].value_counts())

bins = [0,16,20,24,36]
group_names = ['Low','Medium','High','Very High']
df['Study_Category']= pd.cut(df['Hours_Studied'], bins=bins, labels=group_names)
print(df['Study_Category'].value_counts())



df['Exam_Score'] = df['Exam_Score'].clip(lower=0, upper=100)
df['Exam_Score'] = df['Exam_Score_Pass_Fail'].apply(lambda x:'Pass' if x >= 70 else 'Fail')
df['Previous_Exam_Score_Pass_Fail'] =df['Previous_Exam_Score_Pass_Fail'].apply(lambda x:'Pass' if x >= 70 else 'Fail')
df[['Exam_Score_Pass_Fail','Previous_Exam_Score_Pass_Fail']].value_counts()



print(df.isnull().sum())
print(df.duplicated().sum())
print(df.describe())


print(df[['Gender','Distance_from_Home','Parental_Involvement','Internet_Access','Tutoring_Sessions','Learning_Disabilities','Parental_Education_Level','Extracurricular_Activities','Access_to_Resources','Motivation_Level','Family_Income','Teacher_Quality','School_Type','Peer_Influence','Physical_Activity']].nunique())


print(df.info())


#df.to_csv("Cleaned_StudentPerformanceFactor.csv" , index=False) 



