import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression as SklearnLogReg

X, y = make_moons(n_samples=10000, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


class LogisticRegressionGD:
    def __init__(self, eta=0.05, n_iter=100, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.cost_ = []

        for i in range(self.n_iter):
            net_input = self.net_input(X)
            output = self.activation(net_input)
            errors = (y - output)
            self.w_[1:] += self.eta * X.T.dot(errors)
            self.w_[0] += self.eta * errors.sum()

            eps = 1e-15
            cost = (-y.dot(np.log(output + eps)) - ((1 - y).dot(np.log(1 - output + eps))))
            self.cost_.append(cost)
        return self

    def net_input(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, z):
        return 1. / (1. + np.exp(-np.clip(z, -250, 250)))

    def predict_proba(self, X):
        return self.activation(self.net_input(X))

    def predict(self, X):
        return np.where(self.predict_proba(X) >= 0.5, 1, 0)


tree_gini = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
tree_entropy = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)

rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)

svm = SVC(probability=True, kernel='rbf', C=1.0, random_state=42)

voting_clf = VotingClassifier(
    estimators=[('lr', SklearnLogReg()), ('rf', rf), ('svm', svm)],
    voting='soft'
)

custom_lr = LogisticRegressionGD(eta=0.01, n_iter=500)

models = {
    "Custom LogReg": custom_lr,
    "Tree (Gini)": tree_gini,
    "Tree (Entropy)": tree_entropy,
    "Random Forest": rf,
    "SVM": svm,
    "Ensemble": voting_clf
}

print(f"{'Model':<15} | {'Train Acc':<10} | {'Test Acc':<10}")
print("-" * 45)

for name, model in models.items():
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print(f"{name:<15} | {train_acc:.4f}    | {test_acc:.4f}")

def plot_decision_boundary(clf, X, y, title):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, edgecolor='k', alpha=0.5)
    plt.title(title)
    plt.show()


plot_decision_boundary(voting_clf, X_test, y_test, "Ensemble (Voting) Decision Boundary")