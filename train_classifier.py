import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report # <--- ADDED classification_report
import numpy as np

# 1. Load the data 
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Convert list format to numpy arrays 
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# 2. Split the dataset (80% for training, 20% for testing)
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

# 3. Initialize the Random Forest Classifier
model = RandomForestClassifier()

# 4. Train the model! 
model.fit(x_train, y_train)

# 5. Check accuracy
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f'\nOverall Accuracy: {score * 100:.2f}%\n')

# --- THIS WILL PRINT YOUR EXACT PER-CLASS TABLE ---
print("================ PER-CLASS CLASSIFICATION PERFORMANCE ================")
print(classification_report(y_test, y_predict))
print("======================================================================")

# 6. Save the trained model to a file
f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()