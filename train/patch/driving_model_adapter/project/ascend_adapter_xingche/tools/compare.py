import ast
import inspect
import textwrap

def format_code(source_code):
    source_code = textwrap.dedent(source_code)
    # 只 rstrip，不过滤空行，避免破坏多行字符串内容
    lines = [line.rstrip() for line in source_code.splitlines()]
    source_code = '\n'.join(lines)
    return source_code


def normalize_string_constants(node):
    """递归规范化 AST 中所有字符串常量，消除续行缩进差异"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        node.value = ' '.join(node.value.split())
    for child in ast.iter_child_nodes(node):
        normalize_string_constants(child)


def is_same_functions(func1, func2):
    """忽略空格、注释、字符串内部空白差异"""
    try:
        src1 = format_code(inspect.getsource(func1))
        src2 = format_code(inspect.getsource(func2))

        tree1 = ast.parse(src1)
        tree2 = ast.parse(src2)

        normalize_string_constants(tree1)
        normalize_string_constants(tree2)

        return ast.unparse(tree1) == ast.unparse(tree2)
    except Exception as e:
        print(e)
        return False

def is_same(obj, name, ref, allow_missing=False):
    # allow_missing: 方法不存在时算通过(新增=True)/不通过(替换现有=False)"""
    if not hasattr(obj, name):
        return allow_missing
    try:
        return is_same_functions( getattr(obj, name) , ref)
    except Exception as e:
        print(f"  [same] {name} failed: {e}")
        return False
