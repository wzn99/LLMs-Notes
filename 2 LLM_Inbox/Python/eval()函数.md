`eval()` 是 Python 中的一个内置函数，用于动态执行一个字符串形式的 Python 表达式，并返回表达式的结果。

去掉参数最外侧括号并执行余下语句的函数

```Plain
a=eval(tempstr[0:-1]) # "12.3"变为12.3
```

> 两行写一个计算器

```Plain
s = input()
print("{:.2f}".format(eval(s)))
```

### 1. **基本用法**

`eval(expression, globals=None, locals=None)`

- `**expression**`：一个字符串，包含合法的 Python 表达式。
- `**globals**`：可选参数，指定全局命名空间（如变量和函数）。
- `**locals**`：可选参数，指定局部命名空间（通常是局部变量的字典）。

### 示例：

```Python
x = 1
expr = "x + 2"
result = eval(expr)
print(result)
```

输出：

```Plain
3
```

在这个例子中，`eval()` 将字符串 `"x + 2"` 作为表达式执行，结果为 3。

### 2. **执行简单表达式**

`eval()` 可以用于执行简单的数学表达式或逻辑表达式。

- **数学表达式：**
    
    ```Python
    expr = "3 * (4 + 5)"
    print(eval(expr))
    ```
    
    输出：
    
    ```Plain
    27
    ```
    
- **逻辑表达式：**
    
    ```Python
    expr = "5 > 3"
    print(eval(expr))  # 返回 True
    ```
    
    输出：
    
    ```Plain
    True
    ```
    

### 3. **执行带有变量的表达式**

`eval()` 可以在执行字符串表达式时引用已有的变量：

```Python
x = 10
y = 5
expr = "x * y"
print(eval(expr))  # 返回 50
```

### 4. **使用** `**globals**` **和** `**locals**` **参数**

你可以通过指定 `globals` 和 `locals` 参数来控制在表达式中使用的变量范围：

```Python
expr = "a + b"
globals_dict = {'a': 5}
locals_dict = {'b': 10}
print(eval(expr, globals_dict, locals_dict))  # 返回 15
```

### 5. **安全性问题**

由于 `eval()` 会直接执行传入的字符串表达式，如果传入的字符串包含恶意代码，可能会带来安全风险。比如，用户可以通过 `eval()` 执行诸如删除文件等恶意操作：

```Python
eval("__import__('os').system('rm -rf /')")
```

因此，**避免在不可信的输入上使用** `**eval()**` 是非常重要的，特别是在用户输入可能作为表达式的一部分时。

### 6. **使用** `**literal_eval**` **替代**

在很多场景下，如果只需要安全地将字符串转换为基础的 Python 数据类型（如列表、字典、元组、整数等），可以使用 `ast.literal_eval()` 来代替 `eval()`，因为它只会解析字面值表达式：

```Python
import ast
expr = "[1, 2, 3]"
print(ast.literal_eval(expr))  # 安全的字符串解析
```

`ast.literal_eval()` 会避免执行任意代码，只能解析基础数据结构，如数字、列表、元组、字典、字符串等。

### 总结：

- `**eval()**` 动态执行字符串形式的表达式。
- 它能灵活执行简单的数学、逻辑表达式，甚至涉及变量的表达式。
- **注意安全风险**，避免在不受信任的输入上使用 `eval()`。
- 使用 `ast.literal_eval()` 来解析简单的字面值表达式更安全。

你在使用 `eval()` 时是否有特定的用例或疑问？