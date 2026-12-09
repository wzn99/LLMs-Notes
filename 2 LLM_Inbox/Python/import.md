# 三种import方式

```Python
import turle  #引入
turtle.cirle()  #使用
#能避免函数重名问题

from tutle import *  # 或from tutle import circle
circle...()  #直接通过函数名调用
# 可能会出现函数重名的问题

import turtle as t
t.circle()
# 易于调用，减少冗余，且能避免函数重名问题
```

import自己的库的两种方法：

1. import指定目录下的模块
2. 把自己写的模块放到python环境对应的文件夹中

# 导不进包

[import看似简单，实则埋坑不少 | Python 易错点_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1p3DVY6E5A?spm_id_from=333.788.videopod.sections&vd_source=17597e9b07ecaf6a88f54f669bf4b23a)

import搜寻模块的逻辑：

- 直接导入时：搜索sys.path列表。
    - sys.path包含：
        - ==当前工作目录，即当前运行文件所在的目录==。
        - 标准库
        - 第三方库的路径。
    - 问题：如果并非启动脚本，无法找到自己按目录导入的包。
    - 解决方法：
        - sys.append()
        - 使用相对导入：
            
            ![](images/image%201.png)
            
- 相对导入时从module的__package__中寻找。
    - 注意：相对导入必须使用`from x import x`的导入方法，`import ..x`是非法的
    - 问题：如果为启动脚本，__package__会被设置为None。
    - 解决方法：在包外面新建一个文件来启动。

  

# Python库的分类

- **标准库**
    - 定义：Python自带的库，随 Python 环境一起安装，无需额外安装。
    - 特点: 覆盖常见的功能需求，具有广泛的兼容性和稳定性。
    - os、sys、time、json、csv、re、math…
- **内置库**
    - 定义: 严格来说是标准库的一部分，但区别在于它们是 Python 解释器的核心功能，直接由解释器提供。
    - print()、len()、int()、str() 等内置函数
- **第三方库**
    - 定义: 由社区或公司开发，需通过包管理工具（如 pip）安装。
    - 特点: 提供额外的功能，涵盖更专业或特定领域的需求。
- **自定义库**
    - 定义: 用户根据自己的需求开发的模块或库。
    - 组织方式: 通常存储在 `.py` 文件或文件夹（包）中，可以通过 `import` 使用。

## import顺序

标准库导入→第三方库导入→应用程序指定导入

# 常用的Python标准库

```Python
from collections import deque
que = deque()  # 定义双端队列，可以传入一个序列
cur = deque.popleft()  # 出队
deque.append(cur)  # 入队
# 栈可以直接用list append()入栈 pop()出栈

from collections import defaultdict
count = defaultdict(int)  # 定义字典并设置默认值

from collections import Counter
count = Counter(nums) # 统计频率

from functools import lru_cache
@lru_cache(None)  # 使用 lru_cache 装饰器缓存 dfs 函数的结果，避免重复计算
def dfs(x: int, y: int) -> int:

import heapq
heapq.heapify(pq)  # 最小堆化
heapq.heappush(pq, (cur.val, count))  # 加入一个元素（可以是元组）到最小堆中 
heapq.heappop(pq)  # 取出堆顶

import math
math.ceil(n / (2 * cur_length))  # 向上取整

from itertools import pairwise 
list(pairwise([1, 2, 3, 4]))  # 输出: [(1, 2), (2, 3), (3, 4)]

from itertools import accumulate 
prefix = list(accumulate(nums))

from random
x = random.randint(1, r)  # 在范围[1, r]中生成一个随机整数x

from bisect import bisect_left
idx = bisect_left(nums, x)  # 二分查找nums中第一个>=x的元素的索引

import sys
sys.path.append('/home/data1/lk/LLM/function_call')  # 添加搜索模块的路径
```