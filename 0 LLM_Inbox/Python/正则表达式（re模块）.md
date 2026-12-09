`re`库用于处理正则表达式。

正则表达式是一种用于匹配字符串模式的语言。

`re`库提供了多种用于模式匹配、替换和分割字符串的函数。

### 常用函数

1. `**re.match()**`
    
    - 尝试从字符串的起始位置匹配模式。
    - 如果匹配成功，则返回一个匹配对象，否则返回 `None`。
    
    ```Python
    import re
    result = re.match(r'\d+', '123abc')
    print(result.group())  # 输出: 123
    ```
    
2. `**re.search()**`
    
    - 搜索整个字符串，找到第一个匹配的模式。
    - 如果匹配成功，则返回一个匹配对象，否则返回 `None`。
    
    ```Python
    result = re.search(r'\d+', 'abc123def')
    print(result.group())  # 输出: 123
    ```
    
3. `**re.findall()**`
    
    - 返回字符串中所有与模式匹配的部分，以列表的形式返回。
    
    ```Python
    result = re.findall(r'\d+', 'abc123def456')
    print(result)  # 输出: ['123', '456']
    ```
    
4. `**re.sub()**`
    
    - 用另一个字符串替换匹配的模式。
    
    ```Python
    result = re.sub(r'\d+', 'X', 'abc123def456')
    print(result)  # 输出: abcXdefX
    ```
    
5. `**re.split()**`
    
    - 按匹配的模式分割字符串，返回一个列表。
    
    ```Python
    result = re.split(r'\d+', 'abc123def456')
    print(result)  # 输出: ['abc', 'def', '']
    ```
    

### 常用正则表达式符号

- `**.**` 匹配任何字符（除了换行符）
- `**^**` 匹配字符串的开头
- `**$**` 匹配字符串的结尾
- `**\d**` 匹配任何数字，等价于 `[0-9]`
- `**\w**` 匹配字母、数字或下划线
- `**\s**` 匹配空白字符
- 匹配前一个字符0次或多次
- `**+**` 匹配前一个字符1次或多次
- `**?**` 匹配前一个字符0次或1次
- `**{n}**` 匹配前一个字符正好n次
- `**|**` 表示或操作

### 预编译正则表达式

可以使用 `re.compile()` 预编译正则表达式，以提高重复使用时的效率。

```Python
pattern = re.compile(r'\d+')
result = pattern.findall('abc123def456')
print(result)  # 输出: ['123', '456']
```