计算某算法某段代码执行时间的方法：

```Python
import time

start_time = time.time()
s = Solution()
print(s.solveNQueens(15))
end_time = time.time()
print(f"Algorithm execution time: {end_time - start_time} seconds")
```