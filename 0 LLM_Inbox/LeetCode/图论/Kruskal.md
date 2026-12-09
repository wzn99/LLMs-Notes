[https://kamacoder.com/problempage.php?pid=1053](https://kamacoder.com/problempage.php?pid=1053)

# Kruskal

## 流程

重复以下操作直到处理完所有边：

1. 选择剩余边中权值最小的。
2. 如果不会构成环，则将它加入树中。

## 对比Prim和Kruskal

[[Prim]]

时间复杂度：

- Prim：v2。
- Kruskal：eloge。

如何选择：稠密图用Prim，稀疏图用Kruskal。

```Python
class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size + 1))  # 初始化每个节点的父节点为自己

    def find(self, u):
        # 查找根节点，并进行路径压缩
        if self.parent[u] != u:
            self.parent[u] = self.find(self.parent[u])
        return self.parent[u]

    def union(self, u, v):
        # 合并两个节点所属的集合
        root_u, root_v = self.find(u), self.find(v)
        if root_u != root_v:
            self.parent[root_v] = root_u  # 将 v 的根连接到 u 的根上

    def is_same(self, u, v):
        # 判断两个节点是否属于同一集合
        return self.find(u) == self.find(v)


# 读取节点数和边数
v, e = map(int, input().split())
edges = []
# 读取边
for _ in range(e):
    v1, v2, val = map(int, input().split())
    edges.append([v1, v2, val])
edges.sort(key=lambda e: e[2])
res = 0
uf = UnionFind(v + 1)  # 顶点编号是1-v
for v1, v2, val in edges:
    if not uf.is_same(v1, v2):
        res += val
        uf.union(v1, v2)
print(res)
```

eloge，排序。

e，python中sort的时间复杂度。