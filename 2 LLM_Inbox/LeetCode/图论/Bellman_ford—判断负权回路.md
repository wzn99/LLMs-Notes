[https://kamacoder.com/problempage.php?pid=1153](https://kamacoder.com/problempage.php?pid=1153)

# 思路

没有负权回路的话，松弛一定次数后`min_dist`就不会变化了，这个次数最大为`n-1`。

有负权回路的话，如果一直松弛，`min_dist` 会一直变小。

因此，判断第`n`次松弛时`min_dist` 是否会更新就能判断出是否有负权回路。

```Python
n, m = map(int, input().strip().split())
edges = []
for _ in range(m):
    src, dest, weight = map(int, input().strip().split())
    edges.append([src, dest, weight])

min_dist = [float("inf")] * (n + 1)
min_dist[1] = 0  # 起点处距离为0

# 松弛v-1次
for i in range(n):
    for src, dest, weight in edges:
        if min_dist[src] != float('inf') and min_dist[src] + weight < min_dist[dest]:
            min_dist[dest] = min_dist[src] + weight
            if i == n - 1:
                print("circle")
                exit()

if min_dist[-1] == float('inf'):
    print('unconnected')
else:
    print(min_dist[-1])
```

ve，v。

也可以用[[SPFA（Queue improved Bellman-Ford）]] 优化：如果没有负权回路，一个顶点最多入队`n-1`次（因为最多只有`n-1`条边可以松弛它）；如果有负权回路，可以一直绕，有无数走法可以松弛。因此可以统计每个顶点入队的次数，达到`n`说明有负权回路。