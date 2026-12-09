[https://kamacoder.com/problempage.php?pid=1152](https://kamacoder.com/problempage.php?pid=1152)

# **Bellman_ford算法的思想**

## 作用

用于解决有负权值边的单源最短路径问题。

## 松弛（relax）

==松弛，即用一条边来缩短到达该边终点的距离。==

如果有一条边，从`A`到`B`，权值为`val`，`min_dist[A]`已经更新（即A已经可达），则可以用于松弛B，`min_dist[B] = min(min_dist[A]+ val, min_dist[B])` 。

## 流程

松弛一次的操作：

- 遍历所有边`e`（从`A`到`B`，权值为`val`），如果`min_dist[A]`已经确定，则用`e`来松弛`B`。

松弛次数：

- 松弛k次，就能确定`从起点经过k边条到达的点`的最短距离。
- 松弛次数过多不会影响结果，除非有负环。
- 有v个顶点的图中，最远也只能距离起点`v-1`条边。
- 因此，松弛`n-1`次，就能确定到终点的距离。

```Python
n, m = map(int, input().strip().split())
edges = []
for _ in range(m):
    src, dest, weight = map(int, input().strip().split())
    edges.append([src, dest, weight])

min_dist = [float("inf")] * (n + 1)
min_dist[1] = 0  # 起点处距离为0

# 松弛v-1次
for i in range(1, n):
    for src, dest, weight in edges:
        if min_dist[src] != float('inf') and min_dist[src] + weight < min_dist[dest]:
            min_dist[dest] = min_dist[src] + weight

if min_dist[-1] == float('inf'):
    print('unconnected')
else:
    print(min_dist[-1])
```

ve，松弛v-1次，每次遍历所有边。

v，min_dist长度为v，算法复杂度不包含存储图的复杂度。