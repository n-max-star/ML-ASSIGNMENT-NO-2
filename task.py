from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import pandas as pd

# Load MNIST dataset
print("Loading MNIST dataset...")
mnist = fetch_openml('mnist_784', version=1)

# Convert to pandas DataFrame and Series
x = pd.DataFrame(mnist.data)  # Convert to pandas DataFrame
y = pd.Series(mnist.target.astype('int'))  # Convert to pandas Series

# Normalize pixel values
x = x / 255.0

# Split the data using pandas objects
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=60000, test_size=10000, stratify=y, random_state=42
)

# Display first 10 training images
plt.figure(figsize=(12, 5))
for i in range(10):
    plt.subplot(2, 5, i+1)
    # Convert pandas row to numpy array and reshape
    plt.imshow(x_train.iloc[i].values.reshape(28, 28), cmap='gray')
    plt.title(f"Digit: {y_train.iloc[i]}")
    plt.axis('off')
plt.suptitle('First 10 Training Images', fontsize=14)
plt.tight_layout()
plt.show()

print("Training data shape:", x_train.shape)
print("Test data shape:", x_test.shape)
print("Number of classes:", len(set(y)))
print("\nData types:")
print(f"x_train type: {type(x_train)}")
print(f"y_train type: {type(y_train)}")

# Train Gaussian Naive Bayes classifier
print("\nTraining Gaussian Naive Bayes classifier...")
gnb = GaussianNB()
gnb.fit(x_train, y_train)

# Make predictions
y_pred = gnb.predict(x_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Display confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Visualize confusion matrix as heatmap
plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap='Blues', interpolation='nearest')
plt.colorbar()
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix', fontsize=14)

# Add text annotations
for i in range(10):
    for j in range(10):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='red' if i==j else 'black')

plt.xticks(range(10))
plt.yticks(range(10))
plt.tight_layout()
plt.show()

# Display some correct predictions
plt.figure(figsize=(15, 4))
correct_mask = y_pred == y_test
correct_indices = np.where(correct_mask)[0][:8]

for i, idx in enumerate(correct_indices):
    plt.subplot(2, 4, i+1)
    plt.imshow(x_test.iloc[idx].values.reshape(28, 28), cmap='gray')
    plt.title(f"True: {y_test.iloc[idx]}\nPred: {y_pred[idx]}")
    plt.axis('off')
plt.suptitle('Correct Predictions', fontsize=14)
plt.tight_layout()
plt.show()

# Display some incorrect predictions
plt.figure(figsize=(15, 4))
incorrect_mask = y_pred != y_test
incorrect_indices = np.where(incorrect_mask)[0][:8]

for i, idx in enumerate(incorrect_indices):
    plt.subplot(2, 4, i+1)
    plt.imshow(x_test.iloc[idx].values.reshape(28, 28), cmap='gray')
    plt.title(f"True: {y_test.iloc[idx]}\nPred: {y_pred[idx]}")
    plt.axis('off')
plt.suptitle('Incorrect Predictions', fontsize=14)
plt.tight_layout()
plt.show()

# Additional pandas-specific analysis
print("\n=== Pandas Analysis ===")

# Create a DataFrame with predictions vs actual
results_df = pd.DataFrame({
    'True_Label': y_test,
    'Predicted_Label': y_pred,
    'Correct': y_test == y_pred
})

# Show prediction statistics per digit
print("\nAccuracy per digit:")
per_digit_accuracy = results_df.groupby('True_Label')['Correct'].mean() * 100
for digit, acc in per_digit_accuracy.items():
    print(f"Digit {digit}: {acc:.2f}%")

# Create a confusion matrix using pandas crosstab
print("\nConfusion Matrix (using pandas crosstab):")
cm_pandas = pd.crosstab(y_test, y_pred, rownames=['True'], colnames=['Predicted'])
print(cm_pandas)

# Visualize accuracy per digit as bar plot
plt.figure(figsize=(10, 6))
per_digit_accuracy.plot(kind='bar', color='skyblue')
plt.xlabel('Digit', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Accuracy per Digit', fontsize=14)
plt.xticks(rotation=0)
plt.ylim(0, 100)

# Add value labels on bars
for i, v in enumerate(per_digit_accuracy):
    plt.text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Summary statistics
print(f"\nOverall Accuracy: {accuracy * 100:.2f}%")
print(f"Total correct predictions: {results_df['Correct'].sum()}")
print(f"Total incorrect predictions: {(~results_df['Correct']).sum()}")

# Most commonly misclassified digits
misclassified = results_df[~results_df['Correct']]
print("\nMost common misclassifications:")
misclass_pairs = misclassified.groupby(['True_Label', 'Predicted_Label']).size().sort_values(ascending=False).head(5)
for (true, pred), count in misclass_pairs.items():
    print(f"True {true} → Predicted {pred}: {count} times")

# Display class prior probabilities from training data
class_priors = y_train.value_counts(normalize=True).sort_index()
print("\nClass prior probabilities from training data:")
print(class_priors)



mnist = fetch_openml('mnist_784', version=1)
x = mnist.data.to_numpy() / 255.0
y = mnist.target.astype('int').to_numpy()


x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=60000, test_size=10000, stratify=y
)


def compute_priors(y_train):
    classes, counts = np.unique(y_train, return_counts=True)
    priors = counts / len(y_train)
    return dict(zip(classes, priors))


def compute_likelihoods(x_train, y_train):
    classes = np.unique(y_train)
    means, variances = {}, {}
    for c in classes:
        x_c = x_train[y_train == c]
        means[c] = x_c.mean(axis=0)
        variances[c] = x_c.var(axis=0) + 1e-6
    return means, variances

def gaussian_log_prob(x, mean, var):
    return -0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var)


def predict(x, priors, means, variances):
    preds = []
    for sample in x:
        log_probs = {}
        for c in priors.keys():
            log_prior = np.log(priors[c])
            log_likelihood = gaussian_log_prob(sample, means[c], variances[c]).sum()
            log_probs[c] = log_prior + log_likelihood
        preds.append(max(log_probs, key=log_probs.get))
    return np.array(preds)


priors = compute_priors(y_train)
means, variances = compute_likelihoods(x_train, y_train)

y_pred = predict(x_test[:2000], priors, means, variances)


accuracy = accuracy_score(y_test[:2000], y_pred)
print("Test Accuracy:", round(accuracy * 100, 2), "%")


cm = confusion_matrix(y_test[:2000], y_pred)
print("Confusion Matrix:\n", cm)


correct_idx = np.where(y_pred == y_test[:2000])[0][:5]
for i, idx in enumerate(correct_idx):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[idx].reshape(28,28), cmap='gray')
    plt.title(f"T:{y_test[idx]}")
    plt.axis('off')
plt.show()


incorrect_idx = np.where(y_pred != y_test[:2000])[0][:5]
for i, idx in enumerate(incorrect_idx):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[idx].reshape(28,28), cmap='gray')
    plt.title(f"T:{y_test[idx]} P:{y_pred[idx]}")
    plt.axis('off')
plt.show()