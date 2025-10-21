import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the "../input/" directory.
# For example, running this (by clicking run or pressing Shift+Enter) will list the files in the input directory

import os
# print(os.listdir("../input"))

# load the iris dataset
iris_data = pd.read_csv('../input/Iris.csv')

# reusable function for detecting missing data
def missing_value_describe(data):
    # check missing values in training data
    missing_value_stats = (data.isnull().sum() / len(data) * 100) # percentage formula part/whole x 100
    missing_value_col_count = sum(missing_value_stats > 0)
    missing_value_stats = missing_value_stats.sort_values(ascending=False)[:missing_value_col_count]

    # print("Number of columns with missing values: ", missing_value_col_count)

    if missing_value_col_count != 0:
        # print out colum names with missing value percentage
        print("\nMissing percentage (descending): ")
        print(missing_value_stats)
    else:
        print("No missing data!!!")
missing_value_describe(iris_data)


# take a peek
# print(iris_data.head())

# unique identifier won't be needed for model's training and testing...dropping
iris_data = iris_data.drop(['Id'], axis=1)
# print(iris_data.columns)

# dimension
print("the dimension: ", iris_data.shape)

# statistical summary using .describe()
print(iris_data.describe())
# interpreting the output of the statement above
# description shows the data has super low standard deviation (std)
# ranges in centimeters
# the range of the Sepal length is: 4.3 - 7.9
# the range of the Sepal width is: 2.0 - 4.4
# the range of the Petal length is: 1.0 - 6.9
# the range of the Petal width is: 0.1 - 2.5

# determining the class distribution
print(iris_data.groupby('Species').size())

# Exploring data with visualization
# import plotting tool
import matplotlib.pyplot as plt

# iris flower dataset class distribution
nameplot = iris_data['Species'].value_counts().plot.bar(title='Flower class distribution')
nameplot.set_xlabel('class', size=20)
nameplot.set_ylabel('count', size=20)

# bar graph shows equal distribution...very "ideal" in machine learning project
# plt.show()


# box and whisker plots
iris_data.plot(kind='box', subplots=True, layout=(2,2), sharex=False, sharey=False, title="Box and Whisker plot for each attribute")
# plt.show()

# histogram is a tool to help visualize the dataset's value distribution
# plot histogram
iris_data.hist()
# plt.show()

# From the box and whisker plot and the histogram, they show 2 of the attributes has normal distribution. This is the
# assumption for many machine learning algorithms. We can utilize the distribution to model our data

# Multivariate scatter plot helps us to visualize the pair=wise relationship in our dataset
import seaborn as sns
sns.set_theme(style="ticks")
sns.pairplot(iris_data, hue="Species")
# display the sns grid
# plt.show()


# Data Modeling

# classification problem: goal is to predict the flow 'Species' with given 4 features: SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm

# we will use Sklearn to split arrays or matrices into random trains and test subset for training and testing machine learning model

# X will be the features of the flowers, and Y will be the label of the flowers

from sklearn.model_selection import train_test_split

# we will splot data to 80% training data and 20% testing data with random seed of 10

print("Unique values in Species column: ", iris_data['Species'].unique())
X = iris_data.drop(['Species'], axis=1)
Y = iris_data['Species']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=7)
print("X_train shape: ", X_train.shape)
print("X_test shape: ", X_test.shape)
print("Y_train shape: ", Y_train.shape)
print("Y_test shape: ", Y_test.shape)


# Building the models
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import  LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# training the models and evaluating with 10-fold cross validation
models = []

# linear models
models.append(('LR', LogisticRegression(solver='liblinear', multi_class="auto")))
models.append(('LDA', LinearDiscriminantAnalysis()))

# non-linear models
models.append(('CART', DecisionTreeClassifier()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('GNB', GaussianNB()))
models.append(('SVC', SVC(gamma="auto")))

# evaluate each mode in turn
print("Model Accuracy: ")
names = []
accuracy = []
for name, model in models:
    # 10 fold cross validation to evaluate model
    kfold = KFold(n_splits=10, random_state=7, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring='accuracy')

    #display the cross validation results of the current model
    names.append(name)
    accuracy.append(cv_results)
    msg = "%s: accuracy=%f std=(%f)" % (name, cv_results.mean(), cv_results.std())
    print(msg)

# visualize the training with box plot
# ax = sns.boxplot(x=names, y=accuracy) this line is failing
# ax.set_title('Model Accuracy Comparison')


# test KNN, GNB, and SVC models with test data and output their accuracy with confusion matrix together for selecting model

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# models
models = []
models.append(('KNN', KNeighborsClassifier()))
models.append(('GNB', GaussianNB()))
models.append(('SVC', SVC(gamma="auto")))


# evaluate the testing with accuracy score, confusion matrix and classification report with Sklearn

# reusable function to test mour model
def test_model(model):
    model.fit(X_train, Y_train) # train the whole training set
    predictions = model.predict(X_test) # make predictions on test set

    # output model testing results
    print("Accuracy: ", accuracy_score(Y_test, predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(Y_test, predictions))
    print("Classification Report:")
    print(classification_report(Y_test, predictions))

# predict values with our test set
for name, model in models:
    print("-----------------------------------")
    print("Testing model: ", name)
    test_model(model)

# conclusion:
# This kernel described and explored the classic iris dataset with data visualizations.
# Experimented with 4 machine learning models: 2 linear and 4 non-linear models
# Examined the training results with 10-fold cross validation and chose SVC as the best model with testing confusion
# matrix output and classification report