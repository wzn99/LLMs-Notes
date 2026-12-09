[https://kamacoder.com/problempage.php?pid=1155](https://kamacoder.com/problempage.php?pid=1155)

# Floyd算法思想

Floyd算法核心思想是动态规划。它**对边的权值正负没有要求，都可以处理**。

思路：维护一个dp数组，`dp[i][j]`定义为目前（可以经过中间点`1~k`）顶点`i`到顶点`j`的最短距离，不断加入顶点，每次加入一个顶点，以此作为中间点更新dp数组中的所有元素。

如果本层计算（本层计算即k相同，从三维角度来讲） `dp[i][j]` 用到了 本层中刚计算好的 `dp[i][k]` 会有什么问题吗？如果 本层刚计算好的 `dp[i][k]` 比上一层 （即k-1层）计算的 `dp[i][k]` 小，说明确实有 i 到 k 的更短路径，那么基于 更小的 `dp[i][k]` 去计算`dp[i][j]` 没有问题。

# 算法选择

Floyd算法的时间复杂度相对较高，适合 稠密图且源点较多的情况。

如果是稀疏图，Floyd是从节点的角度去计算了，就算只有一条边，那 Floyd的时间复杂度依然是 O(n^3) 。

如果 源点少，多次dijsktra更好，每次n^2。

# 代码

```Python
n, m = map(int, input().split())
# dp[i][j]：目前（可以经过中间点1~k）顶点i到顶点j的最短距离
dp = [[10001] * (n + 1) for _ in range(n + 1)]
# 存储边的时候一定要考虑是有向图还是无向图
# 该题属于无向图，因此存储双向边
for _ in range(m):
    p1, p2, val = map(int, input().split())
    dp[p1][p2] = val
    dp[p2][p1] = val
# Floyd
for k in range(1, n + 1):  # 依次加入中间点1~n-1
    # 遍历dp数组
    for i in range(1, n + 1):  # 错了好几次：把range(1,n+1)写成(1,n+1)，(1,n+1)是个元组
        for j in range(1, n + 1):
            # 考虑经过中间点k是否更近
            dp[i][j] = min(dp[i][j], dp[i][k] + dp[k][j])
# 输入结果
num = int(input())
for _ in range(num):
    src, dest = map(int, input().split())
    if dp[src][dest] == 10001:
        print(-1)
    else:
        print(dp[src][dest])
```

v3，v2。