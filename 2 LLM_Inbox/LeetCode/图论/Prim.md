[https://kamacoder.com/problempage.php?pid=1053](https://kamacoder.com/problempage.php?pid=1053)

# Prim

## 邻接矩阵

Prim从节点出发，因此更适合稠密图，而邻接矩阵适合存储稠密图。

```Python
# 读取节点数和边数
v, e = map(int, input().split())
# 读取边，用邻接矩阵保存图
graph = [[10001] * (v + 1) for _ in range(v + 1)]
for _ in range(e):
    v1, v2, val = map(int, input().split())
    graph[v1][v2] = graph[v2][v1] = val  # 保存边时，要注意是有向图还是无向图
visited = [False] * (v + 1)  # 顶点i是否已加入树
min_dist = [10001] * (v + 1)  # 顶点i到树的最小距离

for _ in range(v):
    min_val, min_idx = 10002, -1
    # 寻找1~v中哪个还没添加的节点距离树最近（min_dist最小）
    for j in range(1, v + 1):
        if not visited[j] and min_dist[j] < min_val:
            min_val, min_idx = min_dist[j], j
    # 把最近节点加入树
    visited[min_idx] = True
    # 更新min_val
    for j in range(1, v + 1):
        # 如果还没添加顶点i，且新添加的节点可以缩短i到树的距离，则更新
        if not visited[j] and graph[min_idx][j] < min_dist[j]:
            min_dist[j] = graph[min_idx][j]

# 减去min_dist[0]和min_dist[1]，因为顶点0不存在，顶点1最初直接添加到树中，没带来边
print(sum(min_dist) - 2 * 10001)
```

v2，要加入v个顶点，每加入一个遍历min_dist找最小值。

v2，邻接矩阵。

## 邻接矩阵

```Python
# 读取节点数和边数
v, e = map(int, input().split())

# 初始化邻接表
graph = [[] for _ in range(v + 1)]

# 读取边
for _ in range(e):
    v1, v2, val = map(int, input().split())
    graph[v1].append([val, v2])
    graph[v2].append([val, v1])

# Prim 算法的实现
visited = [False] * (v + 1)  # 节点是否已加入树
min_dist = [10001] * (v + 1)  # 每个节点到当前生成树的最小距离

for _ in range(v):
    # 寻找未访问节点中min_dist最小的节点
    min_val, min_idx = 10002, -1
    for i in range(1, v + 1):
        if not visited[i] and min_dist[i] < min_val:
            min_val, min_idx = min_dist[i], i
    # 将该节点加入树，并累加总权值
    visited[min_idx] = True
    # 更新相邻节点的min_dist
    for weight, neighbor in graph[min_idx]:
        if not visited[neighbor] and weight < min_dist[neighbor]:
            min_dist[neighbor] = weight

# 输出最小生成树的总权值
print(sum(min_dist) - 2 * 10001)
```

v2，要加入v个顶点，每加入一个遍历min_dist找最小值。

v+e，邻接表。

## 堆优化

遍历min_dist找最小值的环节可以用堆优化。

详见：