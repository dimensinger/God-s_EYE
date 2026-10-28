"""查看 PKL 文件内容."""
import pickle, sys

path = sys.argv[1] if len(sys.argv) > 1 else "output/run_20260620/f429_data.pkl"

with open(path, 'rb') as f:
    d = pickle.load(f)

print(f"文件: {path}")
print(f"字段数: {len(d)}")
print()

for k, v in d.items():
    t = type(v).__name__
    if hasattr(v, 'shape'):
        print(f"{k}:")
        print(f"  类型: {t}")
        print(f"  shape: {v.shape}")
        print(f"  dtype: {v.dtype}")
        # 展平打印前几个值
        flat = v.ravel()
        n = min(10, len(flat))
        print(f"  前{n}个值: {flat[:n].tolist()}")
    elif isinstance(v, list):
        print(f"{k}: list")
        print(f"  长度: {len(v)}")
        print(f"  前10个: {v[:10]}")
        if len(v) == 54:
            for i in range(6):
                start = i * 9
                face_names = ['+Z', '+Y', '+X', '-Z', '-Y', '-X']
                print(f"  [{start:>2}-{start+8:<2}] ({face_names[i]}): {v[start:start+9]}")
    elif isinstance(v, str):
        print(f"{k}: str = {v!r}")
    elif isinstance(v, float):
        print(f"{k}: float = {v:.6f}")
    elif isinstance(v, int):
        print(f"{k}: int = {v}")
    else:
        print(f"{k}: {t} = {v}")
    print()
