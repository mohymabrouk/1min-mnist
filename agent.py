class Agent:

    def __init__(self, output_dim=10, n_ferns=50, fern_depth=25, seed=42):
        self.model = RandomForestClassifier(
            n_estimators=n_ferns,
            max_depth=fern_depth,
            random_state=seed,
            n_jobs=-1 
        )

    def train(self, X_train, y_train):
        n_samples = X_train.shape[0]
        if X_train.ndim > 2:
            X_train_reshaped = X_train.reshape(n_samples, -1)
        else:
            X_train_reshaped = X_train
        self.model.fit(X_train_reshaped, y_train)

    def predict(self, X):
        n_samples = X.shape[0]
        if X.ndim > 2:
            X_reshaped = X.reshape(n_samples, -1)
        else:
            X_reshaped = X
        return self.model.predict(X_reshaped)
