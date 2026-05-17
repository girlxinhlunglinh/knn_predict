# ==================================================
# LDA + KNN (THỬ NHIỀU K)
# ==================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)

# ==================================================
# 1. Đọc dữ liệu
# ==================================================

data = pd.read_csv("processed_online_shoppers.csv")

# ==================================================
# 2. Encode Month
# ==================================================

if 'Month_encoded' in data.columns:
    data = data.drop('Month_encoded', axis=1)

month_encoder = LabelEncoder()

data['Month_encoded'] = month_encoder.fit_transform(data['Month'])

# ==================================================
# 3. Encode VisitorType
# ==================================================

if 'VisitorType_encoded' not in data.columns:

    visitor_encoder = LabelEncoder()

    data['VisitorType_encoded'] = visitor_encoder.fit_transform(
        data['VisitorType']
    )

# ==================================================
# 4. Bỏ cột text
# ==================================================

data = data.drop(['Month', 'VisitorType'], axis=1)

# ==================================================
# 5. Chia X và y
# ==================================================

X = data.drop('Revenue', axis=1)
y = data['Revenue']

# ==================================================
# 6. Train/Test Split
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ==================================================
# 7. Scaling
# ==================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================================================
# 8. LDA
# ==================================================

# Vì dataset có 2 class:
# Revenue = 0 và Revenue = 1
# nên LDA tối đa chỉ còn 1 chiều

lda = LinearDiscriminantAnalysis(n_components=1)

X_train_lda = lda.fit_transform(X_train_scaled, y_train)
X_test_lda = lda.transform(X_test_scaled)

print("=" * 60)
print("LDA SHAPE")
print("=" * 60)

print("Original shape :", X_train_scaled.shape)
print("After LDA      :", X_train_lda.shape)

# ==================================================
# 9. Thử nhiều K
# ==================================================

k_values = [1, 3, 5, 7, 9, 11, 13, 15]

print("\n" + "=" * 60)
print("LDA + KNN RESULTS")
print("=" * 60)

best_k = None
best_f1 = 0

for k in k_values:

    # ==============================================
    # KNN
    # ==============================================

    knn = KNeighborsClassifier(
        n_neighbors=k,
        algorithm='kd_tree'
    )

    knn.fit(X_train_lda, y_train)

    # ==============================================
    # Predict
    # ==============================================

    y_pred = knn.predict(X_test_lda)

    # ==============================================
    # Metrics
    # ==============================================

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    # ==============================================
    # Print result
    # ==============================================

    print(f"\nK = {k}")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"Recall   : {recall:.4f}")

    # ==============================================
    # Best K
    # ==============================================

    if f1 > best_f1:
        best_f1 = f1
        best_k = k

# ==================================================
# 10. Best Result
# ==================================================

print("\n" + "=" * 60)
print("BEST RESULT")
print("=" * 60)

print(f"Best K        : {best_k}")
print(f"Best F1-score : {best_f1:.4f}")