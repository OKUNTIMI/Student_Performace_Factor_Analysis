import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Cleaned_Student_Performance.csv")
print(df.shape)

print(df[['age','study_hours','attendance_percentage','math_score','science_score','english_score','overall_score']].describe())

distance_perf=df.groupby('distance')['overall_score'].agg(['mean','median','std','count']).sort_values('mean', ascending=False)
print(distance_perf)

correlation_cols=['study_hours','attendance_percentage','math_score','science_score','english_score','overall_score']
corr_matrix=df[correlation_cols].corr()
print(corr_matrix)

study_methon_impact=pd.crosstab(df['study_method'],df['final_grade'], normalize='index')*100
print(study_methon_impact)

unique_values=['gender','school_type','parent_education','internet_access','extra_activities','study_method','final_grade','distance','pass_fail']
for col in unique_values:
    print(df[col].value_counts())
    print("\n")

sns.set_theme(style='whitegrid')

plt.figure(figsize=(10,6))
sns.boxplot( x='distance', y='overall_score', data=df , order=['near','moderate','far','very far'] )
plt.title('Distribution of Overall Score by Commtute Distance')
plt.savefig('SPBoxplot.png')

plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm',fmt=".2f")
plt.title('Correlation Heatmap: Habit vs Academic Success')
plt.savefig('SPHeatmap.png')

plt.figure(figsize=(10,6))
df.groupby('parent_education')['overall_score'].mean().sort_values().plot(kind='barh',color='skyblue')
plt.title('Average Overall Score by Parent Education Level')
plt.xlabel('Average Score')
plt.savefig('SPParent_Edu_Impact.png')



