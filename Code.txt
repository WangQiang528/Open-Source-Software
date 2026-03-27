#!/usr/bin/env python3
"""
电子封装翘曲（warpage）预测 — 完整 Python 脚本
说明：
- 单文件可运行的机器学习流水线：数据加载 / 特征工程 / 预处理 / 模型训练 / 评估 / 模型保存
- 支持：使用合成数据或读取用户 CSV（目标列默认 'warpage_mm'）
- 支持模型：XGBoost（优先），否则随机森林；并提供基于梯度提升的分位数回归示例以估计置信区间
- 输出：评估指标、预测 vs 实际图、残差图、特征重要性（树基/置换）、模型文件

使用示例：
    python warpage_ml_pipeline.py --mode demo
    python warpage_ml_pipeline.py --data ./your_data.csv --target warpage_mm --model xgb --out model.joblib

依赖：
    numpy, pandas, scikit-learn, matplotlib, joblib, xgboost (可选)

作者：ChatGPT（示例代码，工程使用请用真实数据验证并调参）
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
from datetime import datetime

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
import joblib

# --------------------------- 数据生成与加载 ---------------------------

def generate_synthetic_warpage_data(n_samples=2000, random_state=42):
    """生成物理启发式合成数据（仅用于演示）"""
    rng = np.random.RandomState(random_state)
    die_length = rng.uniform(4, 30, n_samples)  # mm
    die_width  = rng.uniform(4, 30, n_samples)  # mm
    die_thickness = rng.uniform(0.2, 1.0, n_samples)  # mm
    substrate_thickness = rng.uniform(0.3, 2.0, n_samples)  # mm
    pcb_cte = rng.uniform(10, 25, n_samples)  # ppm/°C
    mold_cte = rng.uniform(10, 30, n_samples)  # ppm/°C
    reflow_peak = rng.uniform(220, 260, n_samples)  # °C
    cooling_rate = rng.uniform(0.5, 5.0, n_samples)  # °C/s
    solder_ball_count = rng.randint(10, 100, n_samples)
    solder_ball_diameter = rng.uniform(0.2, 1.0, n_samples)  # mm
    component_height = rng.uniform(0.2, 3.0, n_samples)  # mm
    layer_count = rng.randint(1, 12, n_samples)
    ambient_temp = rng.uniform(15, 45, n_samples)

    underfill = rng.choice([0,1], n_samples, p=[0.45, 0.55])
    solder_type = rng.choice(['SAC305','SAC405','SnPb','LeadFreeFine'], n_samples)
    substrate_material = rng.choice(['FR4','BT','Rogers','Ceramic'], n_samples, p=[0.6,0.2,0.15,0.05])

    die_area = die_length * die_width
    area_ratio = die_area / (substrate_thickness * 100)

    base_warpage = 0.001 * area_ratio * np.abs(pcb_cte - mold_cte)
    thermal_term = 0.0002 * (reflow_peak - 25) * (1.0 / np.maximum(0.1, die_thickness))
    solder_term = 0.0001 * solder_ball_count * solder_ball_diameter / (component_height + 0.1)
    underfill_term = -0.0008 * underfill * die_area**0.3
    cooling_term = 0.0003 * np.maximum(0, 2.5 - cooling_rate)
    layer_term = 0.00005 * (layer_count - 1)**1.2
    noise = rng.normal(0, 0.01, n_samples)

    solder_bias = np.array([0.002 if s=='SnPb' else 0.0 if s=='SAC305' else 0.0015 if s=='SAC405' else 0.0018 for s in solder_type])
    substrate_bias = np.array([0.001 if s=='Ceramic' else 0.0004 if s=='BT' else 0.0006 if s=='Rogers' else 0.0009 for s in substrate_material])

    warpage = (base_warpage + thermal_term + solder_term + underfill_term + cooling_term + layer_term + solder_bias + substrate_bias + noise)
    warpage = np.abs(warpage)

    df = pd.DataFrame({
        'die_length': die_length,
        'die_width': die_width,
        'die_thickness': die_thickness,
        'substrate_thickness': substrate_thickness,
        'pcb_cte': pcb_cte,
        'mold_cte': mold_cte,
        'reflow_peak': reflow_peak,
        'cooling_rate': cooling_rate,
        'solder_ball_count': solder_ball_count,
        'solder_ball_diameter': solder_ball_diameter,
        'component_height': component_height,
        'layer_count': layer_count,
        'ambient_temp': ambient_temp,
        'underfill': underfill,
        'solder_type': solder_type,
        'substrate_material': substrate_material,
        'warpage_mm': warpage
    })
    return df


def load_csv(path, target_col='warpage_mm'):
    """从 CSV 加载数据，检查目标列"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV 文件不存在: {path}")
    df = pd.read_csv(path)
    if target_col not in df.columns:
        raise ValueError(f"目标列 {target_col} 在 CSV 中未找到。请确认列名或使用 --target 指定。")
    return df


# --------------------------- 管线搭建 ---------------------------

def build_preprocessor(X, impute_strategy='mean'):
    """基于输入 DataFrame 自动识别数值/类别列并创建 ColumnTransformer"""
    numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object','category','bool']).columns.tolist()

    # 数值处理：缺失值填充 + 标准化
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy=impute_strategy)),
        ('scaler', StandardScaler())
    ])
    # 类别处理：缺失填充 + one-hot
    from sklearn.preprocessing import OneHotEncoder
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ], remainder='drop')
    return preprocessor, numeric_cols, categorical_cols


def select_regressor(name='xgb', random_state=42, n_jobs=4):
    """根据名称选择回归器（优先 XGBoost）"""
    if name.lower() in ['xgb','xgboost']:
        try:
            import xgboost as xgb
            reg = xgb.XGBRegressor(objective='reg:squarederror', n_jobs=n_jobs, random_state=random_state)
            return reg
        except Exception:
            print('未检测到 xgboost，回退到 RandomForest')
    # 默认 RandomForest
    return RandomForestRegressor(n_jobs=n_jobs, random_state=random_state)


# --------------------------- 训练与评估 ---------------------------

def train_and_evaluate(df, target_col='warpage_mm', model_name='xgb', test_size=0.2, random_state=42,
                       do_search=True, save_model_path=None, n_iter_search=12):
    """训练并评估模型，返回训练好的 pipeline 与评估信息"""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X)
    reg = select_regressor(model_name, random_state=random_state)

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', reg)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    if do_search:
        # 随机搜索的参数空间，兼容 RF 与 XGBoost 的一些常见参数
        param_dist = {
            'regressor__n_estimators': [100, 200, 300, 500],
            'regressor__max_depth': [4, 6, 8, 12, None],
            'regressor__min_samples_split': [2, 5, 10],
        }
        search = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=min(n_iter_search, 20),
                                    scoring='neg_mean_absolute_error', cv=3, verbose=1, n_jobs=1, random_state=random_state)
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        print('Search best params:', search.best_params_)
    else:
        best_pipe = pipeline
        best_pipe.fit(X_train, y_train)
        search = None

    # 评估
    y_pred = best_pipe.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"Test MAE: {mae:.6f} mm, RMSE: {rmse:.6f} mm, R2: {r2:.4f}")

    # 特征名展开（用于重要性展示）
    feature_names = []
    # numeric
    feature_names.extend(numeric_cols)
    # one-hot 后的 categorical 名称
    try:
        ohe = best_pipe.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        cat_cols = categorical_cols
        if len(cat_cols) > 0:
            cat_names = list(ohe.get_feature_names_out(cat_cols))
            feature_names.extend(cat_names)
    except Exception:
        # 无分类或无法获取
        pass

    # 特征重要性
    regressor = best_pipe.named_steps['regressor']
    fi_series = None
    if hasattr(regressor, 'feature_importances_'):
        try:
            import numpy as _np
            fi = regressor.feature_importances_
            if len(fi) == len(feature_names):
                fi_series = pd.Series(fi, index=feature_names).sort_values(ascending=False)
        except Exception:
            fi_series = None

    if fi_series is None:
        # 使用置换重要性作为替代（更稳健）
        print('计算置换重要性（可能较慢）...')
        try:
            X_test_trans = best_pipe.named_steps['preprocessor'].transform(X_test)
            pi = permutation_importance(best_pipe, X_test, y_test, n_repeats=8, random_state=0, n_jobs=1)
            pi_means = pd.Series(pi.importances_mean, index=feature_names).sort_values(ascending=False)
            fi_series = pi_means
        except Exception as e:
            print('置换重要性计算失败：', e)

    # 保存模型
    if save_model_path:
        joblib.dump(best_pipe, save_model_path)
        print('已保存模型到：', save_model_path)

    results = {
        'pipeline': best_pipe,
        'search': search,
        'metrics': {'mae': mae, 'rmse': rmse, 'r2': r2},
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'feature_importance': fi_series,
        'feature_names': feature_names
    }
    return results


# --------------------------- 绘图与报告 ---------------------------

def plot_predictions(y_test, y_pred, out_prefix='warpage', save_fig=True):
    now = datetime.now().strftime('%Y%m%d_%H%M%S')
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    line_min = min(y_test.min(), y_pred.min())
    line_max = max(y_test.max(), y_pred.max())
    plt.plot([line_min, line_max], [line_min, line_max], '--')
    plt.xlabel('实际 warpage (mm)')
    plt.ylabel('预测 warpage (mm)')
    plt.title('预测 vs 实际')
    plt.grid(True)
    if save_fig:
        path = f"{out_prefix}_pred_vs_actual_{now}.png"
        plt.savefig(path, dpi=200, bbox_inches='tight')
        print('保存预测图：', path)
    plt.close()

    # 残差
    residuals = y_test - y_pred
    plt.figure(figsize=(6,4))
    plt.hist(residuals, bins=40)
    plt.title('残差分布 (actual - pred)')
    plt.xlabel('残差 (mm)')
    plt.ylabel('频次')
    plt.grid(True)
    if save_fig:
        path = f"{out_prefix}_residuals_{now}.png"
        plt.savefig(path, dpi=200, bbox_inches='tight')
        print('保存残差图：', path)
    plt.close()


def plot_feature_importance(fi_series, out_prefix='warpage', top_n=20, save_fig=True):
    if fi_series is None:
        print('没有特征重要性可画。')
        return
    now = datetime.now().strftime('%Y%m%d_%H%M%S')
    fi_top = fi_series.head(top_n)
    plt.figure(figsize=(8,5))
    fi_top.plot(kind='bar')
    plt.title('特征重要性（前 %d）' % top_n)
    plt.xlabel('特征')
    plt.ylabel('重要性')
    plt.grid(True)
    if save_fig:
        path = f"{out_prefix}_feature_importance_{now}.png"
        plt.savefig(path, dpi=200, bbox_inches='tight')
        print('保存特征重要性图：', path)
    plt.close()


# --------------------------- 分位数回归（置信区间近似示例） ---------------------------

def train_quantile_models(X_train, y_train, X_valid=None, quantiles=(0.05, 0.5, 0.95), random_state=42):
    """使用 GradientBoostingRegressor 的 quantile loss 训练分位数模型（示例）
    注意：对于大样本/高维数据耗时较多，且需对预处理保持一致。
    返回：dict of trained models keyed by quantile
    """
    models = {}
    for q in quantiles:
        print(f'Training quantile model q={q} ...')
        gbr = GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=300, max_depth=4, random_state=random_state)
        gbr.fit(X_train, y_train)
        models[q] = gbr
    return models


# --------------------------- 主函数与命令行接口 ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Warpage prediction ML pipeline for electronic packaging')
    p.add_argument('--mode', choices=['demo','train'], default='demo', help='demo: use synthetic data; train: use your CSV')
    p.add_argument('--data', type=str, help='输入 CSV 文件路径（包含目标列）')
    p.add_argument('--target', type=str, default='warpage_mm', help='目标列名称，默认 warpage_mm')
    p.add_argument('--test_size', type=float, default=0.2, help='测试集比例')
    p.add_argument('--model', choices=['xgb','rf'], default='xgb', help='回归器选择（xgb 优先, 否则回退到 rf）')
    p.add_argument('--out', type=str, default='warpage_model.joblib', help='训练后模型保存路径')
    p.add_argument('--no_search', action='store_true', help='禁用超参搜索以加快训练')
    p.add_argument('--quantile', action='store_true', help='训练分位数模型以估计置信区间（示例，耗时）')
    p.add_argument('--random_state', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    if args.mode == 'demo':
        print('使用合成示例数据进行演示...')
        df = generate_synthetic_warpage_data(2500, random_state=args.random_state)
    else:
        if not args.data:
            raise ValueError('训练模式需指定 --data /path/to.csv')
        df = load_csv(args.data, target_col=args.target)

    print('样本数量：', len(df))
    results = train_and_evaluate(df, target_col=args.target, model_name=args.model,
                                 test_size=args.test_size, random_state=args.random_state,
                                 do_search=not args.no_search, save_model_path=args.out)

    # 保存一份简要报告
    report = {
        'metrics': results['metrics'],
        'model_path': args.out,
        'n_test': len(results['y_test'])
    }
    report_path = 'train_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print('已保存训练报告：', report_path)

    # 绘图
    plot_predictions(results['y_test'], results['y_pred'], out_prefix='warpage')
    plot_feature_importance(results['feature_importance'], out_prefix='warpage')

    # 如需分位数模型：示例（直接在原始 X_train 上训练，未通过 pipeline）
    if args.quantile:
        print('训练分位数模型（示例）...')
        # 注意：要对特征做与 pipeline 相同的预处理再训练，这里仅示例
        X = df.drop(columns=[args.target])
        y = df[args.target]
        preprocessor, numeric_cols, categorical_cols = build_preprocessor(X)
        X_trans = preprocessor.fit_transform(X)
        X_train_q, X_test_q, y_train_q, y_test_q = train_test_split(X_trans, y, test_size=args.test_size, random_state=args.random_state)
        q_models = train_quantile_models(X_train_q, y_train_q, quantiles=(0.05, 0.5, 0.95), random_state=args.random_state)
        joblib.dump({'preprocessor': preprocessor, 'q_models': q_models}, 'quantile_models.joblib')
        print('已保存 quantile_models.joblib')

    print('流程结束。')


if __name__ == '__main__':
    main()
