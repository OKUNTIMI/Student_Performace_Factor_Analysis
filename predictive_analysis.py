import pandas as pd
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.metrics import accuracy_score, classification_report, r2_score
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.linear_model import LogisticRegression

# 1. Load data
df = pd.read_csv("Cleaned_Student_Performance.csv")

#Encode pass_fail
df['pass_fail'] = df['pass_fail'].map({'fail':0,'pass':1})

#select feacture
X = df[['age','gender','study_hours','school_type','attendance_percentage','internet_access','study_method','parent_education','extra_activities','distance']]
y_class =df['pass_fail']
y_reg=df['overall_score']

#Encode categorical variables
le=LabelEncoder()
for col in X.select_dtypes(include='object').columns:
    X.loc[:,col]= le.fit_transform(X[col])

#classification (Train-Test Split)
X_train_c,X_test_c,Y_train_c,Y_test_c=train_test_split(X,y_class, test_size=0.2,random_state=42)

#regression (Train-Test split)
X_train_r,X_test_r,Y_train_r,Y_test_r=train_test_split(X,y_reg, test_size=0.2,random_state=42)

#standardization
scaler = StandardScaler()
X_train_c=scaler.fit_transform(X_train_c)
X_test_c=scaler.fit_transform(X_test_c)

X_train_r=scaler.fit_transform(X_train_r)
X_test_r=scaler.fit_transform(X_test_r)

#classification
#create a logisticRegression model have we have a benchmark for other model to be used  
#with this model we 
log_reg = LogisticRegression(
    random_state=42
    )

#train the model
log_reg.fit(X_train_c, Y_train_c)

#predict 
y_pred = log_reg.predict(X_test_c)

# Evaluate the result using accuracy 
accuracy = accuracy_score(Y_test_c, y_pred)
print("Logistic Regression Accuracy:", accuracy)

#full evaluation metric
print(classification_report(Y_test_c, y_pred))


# Creating Decision Tree Classifier model (classification)
dt_model = DecisionTreeClassifier(
    random_state=42
    )

# Train the Decision Tree model
dt_model.fit(X_train_c, Y_train_c)

# Predict using the Decision Tree model
y_pred_dt = dt_model.predict(X_test_c)

# Evaluate Decision Tree model Acurracy
dt_accuracy = accuracy_score(Y_test_c, y_pred_dt)
print("Decision Tree Accuracy:", dt_accuracy)

print(classification_report(Y_test_c, y_pred_dt))


# Create Random Forest model (classification)
rf_model = RandomForestClassifier(
    n_estimators=1000,      # number of trees
    random_state=42,
    n_jobs=-1              # use all CPU cores
)

# Train the model
rf_model.fit(X_train_c, Y_train_c)

# Make predictions
y_pred_rf = rf_model.predict(X_test_c)

# Evaluate performance
accuracy = accuracy_score(Y_test_c, y_pred_rf)
print("Random Forest Accuracy:", accuracy)

print(classification_report(Y_test_c, y_pred_rf))


#regression

#Logistic regression
lr = LinearRegression()
lr.fit(X_train_r, Y_train_r)

y_pred_lr = lr.predict(X_test_r)

print("Linear Regression R²:", r2_score(Y_test_r, y_pred_lr))

#Decision Tree (regression)
dt = DecisionTreeRegressor()
dt.fit(X_train_r, Y_train_r)
y_pred_dt = dt.predict(X_test_r)
print("Decision Tree R²:", r2_score(Y_test_r, y_pred_dt))

#Random Forest (regression)
rf = RandomForestRegressor()
rf.fit(X_train_r, Y_train_r)
y_pred_rf = rf.predict(X_test_r)
print("Random Forest R²:", r2_score(Y_test_r, y_pred_rf))



