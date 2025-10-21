import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.svm import NuSVC
from sklearn.tree import ExtraTreeClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score, precision_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, roc_auc_score

import seaborn as sns
import matplotlib.pyplot as plt

def visualise_correlations(df, target="Likelihood_of_Injury", top_n=6):
    """
    Visualises correlations between features and the target variable.
    """
    # Compute correlation matrix
    corr = df.corr(numeric_only=True)

    # Heatmap of full correlation matrix
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (All Features)", fontsize=14)
    plt.show()

    # Correlation with target only
    if target in corr.columns:
        target_corr = corr[target].drop(target).sort_values(key=abs, ascending=False)

        print(f"\nTop {top_n} correlations with {target}:\n")
        print(target_corr.head(top_n))

        # Bar plot for clarity
        plt.figure(figsize=(8, 5))
        sns.barplot(x=target_corr.head(top_n).values, 
                    y=target_corr.head(top_n).index, 
                    palette="viridis")
        plt.title(f"Top {top_n} Correlations with {target}", fontsize=14)
        plt.xlabel("Correlation")
        plt.ylabel("Feature")
        plt.show()
    else:
        print(f"Target '{target}' not found in dataframe.")

def train_models(df):

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForestClassifier": RandomForestClassifier(),
        "ExtraTreesClassifier": ExtraTreesClassifier(),
        "LGBMClassifier": LGBMClassifier(),
        "NuSVC": NuSVC(probability=True),
    }
    X = df.drop(columns= ['Likelihood_of_Injury'], axis=1)
    y = df['Likelihood_of_Injury']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)


    # model stats
    results = []
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        recall = recall_score(y_test, predictions)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        metrics = {
            "Model Name": model_name,
            "Accuracy:": accuracy, 
            "Precision:": precision, 
            "Recall:": recall, 
            "F1 Score:": f1, 
        }
        results.append(metrics)
        print(f"Model Name: {model_name}")
        print(f"Accuracy: {accuracy}")
        print(f"Precision: {precision}")
        print(f"Recall: {recall}")
        print(f"F1 Score: {f1}")
        print("-" * 40)

    results = pd.DataFrame(results)
    return results


def main():
    
    df = pd.read_csv('injury_data.csv')
    
    # Preprocessing
    df['Player_Weight'] = df['Player_Weight'].round(2)
    df['Player_Height'] = df['Player_Height'].round(2)
    df['Training_Intensity'] = df['Training_Intensity'].round(2)

    # Add Columns (BMI, BMI class, Age groups)

    df['BMI'] = df["Player_Weight"] / (df['Player_Height'] / 100) ** 2
    df['BMI'] = df['BMI'].round(2)

    for idx, row in df.iterrows():
        if row['BMI'] < 18.5:
            df.at[idx, 'BMI_class'] = "Underweight"
        elif row['BMI'] < 25.0:
            df.at[idx, 'BMI_class'] = "Normal"
        elif row['BMI'] < 30.0:
            df.at[idx, 'BMI_class'] = "Overweight"
        elif row['BMI'] < 40.0:
            df.at[idx, 'BMI_class'] = "Obese"
        elif row['BMI'] >= 40:
            df.at[idx, 'BMI_class'] = "Severely Obese"
        else:
            print("negative BMI detected!")
            df.at[idx, 'BMI_class'] = None
    print(df[['BMI', 'BMI_class']].head(30))

    # Look at unique and null values (if any)
    df_info = pd.DataFrame(df.dtypes, columns=["Dtype"])
    df_info['Unique'] = df.nunique().values
    df_info['Null'] = df.isnull().sum().values
    print(df_info)

    # convert catagorical to numerical through one-hot encoding
    one_hot_cols = ['BMI_class']
    df_categorical = df[one_hot_cols]
    
    encoder = OneHotEncoder()
    encoded_data = encoder.fit_transform(df_categorical)
    df_encoded = pd.DataFrame(encoded_data.toarray(), columns=encoder.get_feature_names_out(one_hot_cols))
    df_final = pd.concat([df, df_encoded], axis=1)

    df_final.drop(columns=['BMI_class', 'BMI'], inplace=True)
    print(df_final.columns)

    # VISUALISE CORRELATIONS BETWEEN VARIABLES
    visualise_correlations(df_final, target="Likelihood_of_Injury")
    # TRAIN 
    model_results = train_models(df_final)


if __name__ == "__main__":
    main()
