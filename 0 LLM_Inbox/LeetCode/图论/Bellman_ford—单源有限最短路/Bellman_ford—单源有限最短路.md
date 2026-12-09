[https://kamacoder.com/problempage.php?pid=1154](https://kamacoder.com/problempage.php?pid=1154)

# 思路

松弛k次，就能确定`从起点经过k边条到达的点`的最短距离。

因此松弛`k+1`次，就能确定最多经过`k`个顶点最大终点的最短路径。

不能用Dijkstra，因为Dijkstra第`i`轮确定的是距离起点第`i`近的节点的最短距离。

## 边顺序的影响

![](images/image.png)

如果考虑从`1`出发经过0个顶点（即走1条边）到`3` ，那么只松弛一次。

在第一轮松弛中：

- 如果先考虑边2→3，此时min_dist[2]还没更新，即2不可达，因此min_dist[3]不会更新，3不可达，正确。
- 如果先考虑边1→2，min_dist[2]将更新，2在上一轮松弛后明明不可达，却被标为了可达，只会考虑2→3，因此min_dist[3]会被错误更新为0。

解决方法：使用辅助数组`min_dist_pre`记录上一轮松弛后的`min_dist`，该轮使用`min_dist_pre`。

# **Bellman_ford**

```Python
n, m = map(int, input().strip().split())
edges = []
for _ in range(m):
    src, dest, weight = map(int, input().strip().split())
    edges.append([src, dest, weight])
source, destination, k = map(int, input().strip().split())
min_dist = [float("inf")] * (n + 1)
min_dist[source] = 0  # 起点处距离为0

# 松弛v-1次
for i in range(k + 1):
    min_dist_pre = min_dist[:]  # 使用上一轮的min_dist，防止覆盖导致的幻读
    for src, dest, weight in edges:
        if min_dist_pre[src] != float('inf') and min_dist_pre[src] + weight < min_dist_pre[dest]:
            min_dist_pre[dest] = min_dist_pre[src] + weight
    min_dist = min_dist_pre[:]  # 更新min_dist

if min_dist[destination] == float('inf'):
    print('unreachable')
else:
    print(min_dist[destination])
```

ke，松弛k+1次，每次考虑用所有边松弛。

v。

# SPFA

> [!important] ==使用队列时，如何控制处理轮数：每轮获取队列长度size，处理完size个元素则为处理完一轮。==
> 
> 同类题型：[[../../二叉树/层序遍历/层序遍历]]

```Python
from collections import deque

n, m = map(int, input().strip().split())
edges = [[] for _ in range(n + 1)]
for _ in range(m):
    src, dest, weight = map(int, input().strip().split())
    edges[src].append([dest, weight])
source, destination, k = map(int, input().strip().split())
min_dist = [float("inf")] * (n + 1)
min_dist[source] = 0  # 起点处距离为0
queue = deque([source])  # 用于保存上一轮被松弛过的顶点
# 用于标记顶点是否在队列中，用于优化：在队列中的顶点不重复入队
in_queue = [False] * (n + 1)
in_queue[1] = True
count = 0  # 处理的轮数

while queue and count < k + 1:
    size = len(queue)
    min_dist_pre = min_dist[:]
    for i in range(size):
        cur = queue.popleft()
        in_queue[cur] = False
        for dest, weight in edges[cur]:
            if min_dist_pre[cur] != float('inf') and min_dist_pre[cur] + weight < min_dist_pre[dest]:
                min_dist_pre[dest] = min_dist_pre[cur] + weight
                if not in_queue[dest]:
                    queue.append(dest)
                    in_queue[dest] = True
    count += 1
    min_dist = min_dist_pre[:]

if min_dist[-1] == float('inf'):
    print('unconnected')
else:
    print(min_dist[-1])
```

xk，松弛k+1次，每次松弛所需入队的顶点数x取决于图的稠密程度和边的大小关系。

v。