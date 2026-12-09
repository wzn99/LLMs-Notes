[https://kamacoder.com/problempage.php?pid=1203](https://kamacoder.com/problempage.php?pid=1203)

# A*算法思想

Astar是一种BFS的改良版。

- Astar关键在于 `启发式函数`， 也就是 影响BFS或者从容器（队列）里取元素的优先顺序。
    - 启发式函数即`给队列中元素排序`的`权重计算方法` 。
- 在BFS中，我们想搜索，从起点到终点的最短路径，要一层层遍历，而在A*中，沿着一条优先的路径搜索。
- ==搜索到一条到达end的路径就返回==，因此不会完全准确。
- 启发函数越合适，该路径就越接近最短路径。
- A*的缺点：在一次路径搜索中，大量不需要访问的节点都在队列里，会造成空间的过度消耗。

# 复杂度

A * 算法的复杂度取决于启发式函数怎么写。

最坏情况下，A * 退化成广搜，算法的时间复杂度 是O(n * 2)，n 为节点数量。

最佳情况，是从起点直接到终点，时间复杂度为 O(dlogd)，d 为起点到终点的深度，在搜索的过程中也需要堆排序d个元素。

实际上 A * 的时间复杂度是介于 最优 和最坏 情况之间， 可以 非常粗略的认为 A * 算法的时间复杂度是 O(nlogn) ，n 为节点数量。

A * 算法的空间复杂度 O(bd) ，d 为起点到终点的深度，b 是 图中节点间的连接数量，本题因为是无权网格图，所以 节点间连接数量为 4。因为每当搜索深度+1，都会把周围4个节点存入堆中。

# 代码

```Python
import heapq

directions = [(1, 2), (2, 1), (-1, 2), (2, -1), (1, -2), (-2, 1), (-1, -2), (-2, -1)]

# 启发式函数：把权重定义为该点到终点的距离+起点到该点的步数
def distance(xy1, xy2):
    return ((xy1[0] - xy2[0]) ** 2 + (xy1[1] - xy2[1]) ** 2) ** 0.5

def bfs(start, end):
    # 保存搜索到的点到end的距离，和该点坐标
    # 在python的heapq中，如果保存的是元组，则首先按第1个元素排列，第1个一样按第2个
    queue = [(distance(start, end), start)]
    # k-v：当前最少能通过v步到达k点
    step = {start: 0}
    while queue:
        dis, cur = heapq.heappop(queue)
        if cur == end:
            return step[end]
        for d in directions:
            new_xy = (d[0] + cur[0], d[1] + cur[1])
            if 1 <= new_xy[0] <= 1000 and 1 <= new_xy[1] <= 1000:
                if step[cur] + 1 < step.get(new_xy, float('inf')):
                    step[new_xy] = step[cur] + 1
                    heapq.heappush(queue, (distance(new_xy, end) + step[new_xy], new_xy))
    return False

n = int(input())

for _ in range(n):
    x1, y1, x2, y2 = map(int, input().split())
    print(bfs((x1, y1), (x2, y2)))
```