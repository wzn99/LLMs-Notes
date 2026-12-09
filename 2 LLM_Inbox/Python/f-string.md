`f-string`（格式化字符串字面量）提供了一种简洁和高效的方式来格式化字符串。==通过在字符串前加上字母== ==`f`== ==或== ==`F`====，可以将表达式直接嵌入字符串中，Python会自动求值并插入结果。==

### 优势

- **简洁**：相比于传统的`str.format()`方法，`f-string`提供了更为直观和简洁的格式化方式。
    - 如`'{0:b}'.format(int(a, 2) + int(b, 2))`变为`f'{int(a, 2) + int(b, 2):b}'`
- **效率高**：`f-string`的性能通常优于其他字符串格式化方法，因为它==在编译时就已进行求值==，而不像 `str.format()` 在运行时才解析。

# 语法

```Python
# 语法：
f"字符串内容 {表达式}"  
# {} 内部可以包含任何有效的Python表达式，Python会求值并将结果转换为字符串形式
```

# 特性和功能

## **表达式嵌入**

支持任何有效的Python表达式，如==变量、运算、函数调用==等。

```Python
x = 10
y = 5
result = f"The sum of x and y is {x + y}."
print(result)  # The sum of x and y is 15.

data = {"name": "Bob", "age": 25}
message = f"Name: {data['name']}, Age: {data['age']}"
```

## **格式化数字**

可以使用冒号（`:`）指定格式化选项，例如控制数字的精度、宽度或对齐方式。

```Python
pi = 3.14159
formatted = f"Pi is approximately {pi:.2f}."
print(formatted)  # Pi is approximately 3.14
```

# 注意

`f-string`不能直接嵌套，如果需要嵌套格式化，可以先创建一个`f-string`变量，再将其嵌入另一个`f-string`中。