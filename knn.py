# ============================================
# PCA + KNN cho Online Shoppers Dataset
# ============================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)

# ============================================
# 1. Đọc dữ liệu
# ============================================

data = pd.read_csv("processed_online_shoppers.csv")

print("=" * 50)
print("DATASET SHAPE")
print(data.shape)

# ============================================
# 2. Encode lại Month
# ============================================

# Xóa cột encode cũ bị lỗi
if 'Month_encoded' in data.columns:
    data = data.drop('Month_encoded', axis=1)

# Encode Month mới
month_encoder = LabelEncoder()

data['Month_encoded'] = month_encoder.fit_transform(data['Month'])

# ============================================
# 3. Encode VisitorType nếu cần
# ============================================

if 'VisitorType_encoded' not in data.columns:

    visitor_encoder = LabelEncoder()

    data['VisitorType_encoded'] = visitor_encoder.fit_transform(
        data['VisitorType']
    )

# ============================================
# 4. Kiểm tra missing values
# ============================================

print("\nMISSING VALUES")
print(data.isnull().sum())

# ============================================
# 5. Bỏ cột text
# ============================================

data = data.drop(['Month', 'VisitorType'], axis=1)

# ============================================
# 6. Chia X và y
# ============================================

X = data.drop('Revenue', axis=1)
y = data['Revenue']

print("\nX SHAPE:", X.shape)
print("y SHAPE:", y.shape)

# ============================================
# 7. Train/Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("\nTRAIN SIZE:", X_train.shape)
print("TEST SIZE:", X_test.shape)

# ============================================
# 8. Scaling
# ============================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# 9. Thử nhiều số chiều PCA
# ============================================

components_list = [2, 4, 6, 8, 10, 12, 14]

print("\n" + "=" * 60)
print("PCA + KNN RESULTS")
print("=" * 60)

for n in components_list:

    # ========================================
    # PCA
    # ========================================

    pca = PCA(n_components=n)

    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # ========================================
    # KNN
    # ========================================

    knn = KNeighborsClassifier(
        n_neighbors=5,
        algorithm='kd_tree'
    )

    knn.fit(X_train_pca, y_train)

    # ========================================
    # Predict
    # ========================================

    y_pred = knn.predict(X_test_pca)

    # ========================================
    # Metrics
    # ========================================

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    variance = pca.explained_variance_ratio_.sum()

    # ========================================
    # Print Result
    # ========================================

    print(f"\nPCA Components: {n}")
    print(f"Explained Variance: {variance:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Recall: {recall:.4f}")

print("\nDONE!")