[https://kamacoder.com/problempage.php?pid=1152](https://kamacoder.com/problempage.php?pid=1152)

# **SPFA的思想**

Bellman_ford 算法每次松弛 都是对所有边进行松弛。

但真正有效的松弛，是基于已经计算过的节点在做的松弛。

**只需要用 上一次松弛的时候更新过的节点作为出发节点所连接的边 进行松弛就够了**。

# 代码

```Python
from collections import deque

n, m = map(int, input().strip().split())
edges = [[] for _ in range(n + 1)]
for _ in range(m):
    src, dest, weight = map(int, input().strip().split())
    edges[src].append([dest, weight])
min_dist = [float("inf")] * (n + 1)
min_dist[1] = 0  # 起点处距离为0
queue = deque([1])  # 用于保存上一轮被松弛过的顶点
# 用于标记顶点是否在队列中，用于优化：在队列中的顶点不重复入队
in_queue = [False] * (n + 1)
in_queue[1] = True

while queue:
    cur = queue.popleft()
    in_queue[cur] = False
    for dest, weight in edges[cur]:
        if min_dist[cur] != float('inf') and min_dist[cur] + weight < min_dist[dest]:
            min_dist[dest] = min_dist[cur] + weight
            if not in_queue[dest]:
                queue.append(dest)
                in_queue[dest] = True

if min_dist[-1] == float('inf'):
    print('unconnected')
else:
    print(min_dist[-1])
```

k*v，k取决于图的稠密程度，如果是一条线，那每个点只需要入队一次，k=1，如果是完全图，则k最大是v。

v。