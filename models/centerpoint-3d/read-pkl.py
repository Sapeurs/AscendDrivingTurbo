import sys
import pickle

try:
    import numpy as np
except ImportError:
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None


def get_shape(obj):
    """获取对象的形状（如果可能）"""
    if hasattr(obj, 'shape'):
        return obj.shape
    elif isinstance(obj, (list, tuple)):
        return (len(obj),)
    else:
        return None


def print_info(obj, n_rows=5):
    """根据对象类型输出信息"""
    # 字典类型
    if isinstance(obj, dict):
        print("Object is a dictionary with keys:")
        kys = sorted(list(obj.keys()))
        # for key, value in obj.items():
        for key in kys:
            value = obj.get(key)
            print(f"  Key: {key}")
            shape = get_shape(value)
            if shape is not None:
                print(f"    Shape: {shape}")
            # 打印前几行数据
            if pd is not None and isinstance(value, pd.DataFrame):
                print(f"    First {n_rows} rows:")
                print(value.head(n_rows))
            elif np is not None and isinstance(value, np.ndarray):
                print(f"    First {n_rows} rows:")
                print(value[:n_rows])
            elif isinstance(value, (list, tuple)):
                print(f"    First {n_rows} elements: {value[:n_rows]}")
            else:
                print(f"    Value: {repr(value)[:200]}")  # 限制输出长度

    # pandas DataFrame
    elif pd is not None and isinstance(obj, pd.DataFrame):
        print("Object is a pandas DataFrame")
        print(f"Shape: {obj.shape}")
        print("Columns:")
        print(obj.columns.tolist())
        print(f"First {n_rows} rows:")
        print(obj.head(n_rows))

    # numpy 数组
    elif np is not None and isinstance(obj, np.ndarray):
        print("Object is a numpy array")
        print(f"Shape: {obj.shape}")
        print(f"Dtype: {obj.dtype}")
        print(f"First {n_rows} rows:")
        print(obj[:n_rows])

    # 列表或元组
    elif isinstance(obj, (list, tuple)):
        print(f"Object is a {type(obj).__name__} of length {len(obj)}")
        if len(obj) > 0:
            print("First few elements:")
            for i, elem in enumerate(obj[:n_rows]):
                print(f"  {i}: {elem}")

    # 其他类型
    else:
        print(f"Object type: {type(obj)}")
        print(f"Representation: {repr(obj)[:500]}")


def load_pickle(filepath):
    """加载 .pkl 文件，支持多对象"""
    objects = []
    try:
        with open(filepath, 'rb') as f:
            while True:
                try:
                    obj = pickle.load(f)
                    objects.append(obj)
                except EOFError:
                    break
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        sys.exit(1)
    return objects


def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py <path_to_pkl_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    objects = load_pickle(filepath)

    if not objects:
        print("No objects found in pickle file.")
        return

    print(f"Loaded {len(objects)} object(s) from {filepath}")
    for i, obj in enumerate(objects):
        if len(objects) > 1:
            print(f"\n--- Object {i+1} ---")
        print_info(obj)


if __name__ == "__main__":
    print("main...")
    main()