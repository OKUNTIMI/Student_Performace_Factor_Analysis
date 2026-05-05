import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Duspd.csv")

corr = df.corr(numeric_only=True)['exam_score'].sort_values(ascending=False)
print(corr)

print(df.groupby('pass_fail')[['study_hours', 'sleep_hours', 'productivity_score','mental_health_score','focus_index']].mean())


df['study_group'] = pd.cut(
    df['study_hours'], 
    bins=[0, 3, 6, 12], 
    labels=['Low', 'Medium', 'High'],
    )

df.groupby('study_group', observed=False)['pass_fail'].value_counts(normalize=True)


df['low_study_high_social'] = ((df['study_hours'] < 3) & (df['social_media_hours'] > 4))

df.groupby('low_study_high_social')['exam_score'].mean()


df['low_study_high_social'] = ((df['study_hours'] < 3) & (df['social_media_hours'] > 4))

df.groupby('low_study_high_social')['exam_score'].mean()


high_study_low_score = df[(df['study_hours'] > 8) & (df['exam_score'] < 40)]
print(high_study_low_score)


low_study_high_score = df[(df['study_hours'] < 2) & (df['exam_score'] > 40)]
print(low_study_high_score)