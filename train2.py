import warnings
 warnings.filterwarnings("ignore")
 from sklearn.kernel_ridge import KernelRidge
 from sklearn.preprocessing import StandardScaler
 from misc import load_data, prepare_xy, split_data, scale_train_test, train_model, 
evaluate_model, cross_val_mse, save_model
 def main():
 df = load_data()
 X, y = prepare_xy(df)
 X_train, X_test, y_train, y_test = split_data(X, y)
 X_train_scaled, X_test_scaled, scaler = scale_train_test(X_train, X_test)
 scaler_all = StandardScaler()
 X_scaled_all = scaler_all.fit_transform(X)
 model = KernelRidge(alpha=1.0, kernel='rbf')
 model = train_model(model, X_train_scaled, y_train)
 test_mse = evaluate_model(model, X_test_scaled, y_test)
 cv_mse = cross_val_mse(KernelRidge(alpha=1.0, kernel='rbf'), X_scaled_all, y)
 print("KernelRidge")
 print(test_mse)
 print(cv_mse)
 save_model(model, "kernelridge_model.joblib")
 if __name__ == "__main__":
 main()