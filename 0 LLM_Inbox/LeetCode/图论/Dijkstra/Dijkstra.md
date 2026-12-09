[https://kamacoder.com/problempage.php?pid=1047](https://kamacoder.com/problempage.php?pid=1047)

# Dijkstra

## Dijkstra无法解决的问题

![](images/image.png)

有负权值的边。

因为Dijkstra直接选最小的`1`，认为大的值`100`后续再加一定更大，不可能更小。

但有负权值的时候，`100`虽然比`1`大，但后面可以加上`-300`变得更小，因为一开始不能确定最小距离1是不是真的`1`到`3`的最短路径。

## 邻接矩阵

和Prim（[[../Prim]] ）非常像，

区别是Dijkstra中`min_dist`存的是顶点`i`和出发顶点之间的最短距离，而Prim中`min_dist`存的是顶点`i`到生成树的最短距离。

```Python
# 读取节点数和边数
v, e = map(int, input().split())
# 读取边，用邻接矩阵保存图
graph = [[10001] * (v + 1) for _ in range(v + 1)]
for _ in range(e):
    v1, v2, val = map(int, input().split())
    graph[v1][v2] = val  # 保存边时，要注意是有向图还是无向图
visited = [False] * (v + 1)  # 顶点i是否已经确定最短距离
min_dist = [float('inf')] * (v + 1)  # 顶点i到顶点1的最短距离
min_dist[1] = 0  # 顶点1到自己的最大距离是0
for _ in range(v):
    min_val, min_idx = float('inf'), -1
    # 寻找1~v中哪个还没添加的节点距离树最近（min_dist最小）
    for j in range(1, v + 1):
        if not visited[j] and min_dist[j] < min_val:
            min_val, min_idx = min_dist[j], j
    # 把剩下节点中最短的距离确定为该顶点到顶点1最短距离
    visited[min_idx] = True
    # 更新min_val
    for j in range(1, v + 1):
        if not visited[j] and graph[min_idx][j] != 10001 and min_val + graph[min_idx][j] < min_dist[j]:
            min_dist[j] = min_val + graph[min_idx][j]

# 易漏：不可达
if min_dist[-1] == float('inf'):
    print(-1)
else:
    print(min_dist[-1])
```

v2，v2，同Prim。

## 邻接表

```Python
# 读取节点数和边数
v, e = map(int, input().split())
# 初始化邻接表
graph = [[] for _ in range(v + 1)]
# 读取边，因为是有向图，所以只添加v1->v2
for _ in range(e):
    v1, v2, val = map(int, input().split())
    graph[v1].append([val, v2])
visited = [False] * (v + 1)  # 节点的最短距离是否已确定
min_dist = [float('inf')] * (v + 1)
min_dist[1] = 0
for _ in range(v):
    min_val, min_idx = float('inf'), -1
    for i in range(1, v + 1):
        if not visited[i] and min_dist[i] < min_val:
            min_val, min_idx = min_dist[i], i
    visited[min_idx] = True
    for weight, neighbor in graph[min_idx]:
        if not visited[neighbor] and min_val + weight < min_dist[neighbor]:
            min_dist[neighbor] = min_val + weight
if min_dist[-1] == float('inf'):
    print(-1)
else:
    print(min_dist[-1])
```

v2，v+e，同Prim。

## 堆优化

```Python
import heapq

# 读取节点数和边数
v, e = map(int, input().split())
# 初始化邻接表
graph = [[] for _ in range(v + 1)]
# 读取边，因为是有向图，所以只添加v1->v2
for _ in range(e):
    v1, v2, val = map(int, input().split())
    graph[v1].append([val, v2])
visited = [False] * (v + 1)  # 节点的最短距离是否已确定
min_dist = [float('inf')] * (v + 1)
min_dist[1] = 0
# 优先队列（小顶堆），存储 (当前距离, 节点)
priority_queue = [(0, 1)]

while priority_queue:
    # 不用遍历min_dist找最小值
    min_val, min_idx = heapq.heappop(priority_queue)
    visited[min_idx] = True
    for weight, neighbor in graph[min_idx]:
        new_dist = min_val + weight
        if not visited[neighbor] and new_dist < min_dist[neighbor]:
            min_dist[neighbor] = new_dist
            heapq.heappush(priority_queue, (new_dist, neighbor))
            
if min_dist[-1] == float('inf'):
    print(-1)
else:
    print(min_dist[-1])
```

eloge，所有边会入一次堆，而操作（添加/删除）一次堆的用时为loge。

n+e，邻接表。

### 不优化邻接矩阵解法

由于堆优化可以让时间复杂度只依赖于边，适合优化稀疏图。

故不对邻接矩阵解法进行堆优化，因为邻接矩阵不适合存储稀疏图。